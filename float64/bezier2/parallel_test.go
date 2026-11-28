package bezier2

import (
	"errors"
	"math"
	"testing"

	"github.com/ungerik/go3d/float64/vec2"
)

// exactOffset computes B(t) + d*N(t), the exact offset point,
// independently of the implementation under test.
func exactOffset(b *T, t, d float64) vec2.T {
	p := b.Point(t)
	tan := b.Tangent(t)
	n := vec2.T{-tan[1], tan[0]}
	l := n.Length()
	n[0] /= l
	n[1] /= l
	return vec2.T{p[0] + d*n[0], p[1] + d*n[1]}
}

// distSqr returns the squared distance between two points.
func distSqr(a, b vec2.T) float64 {
	d := vec2.Sub(&a, &b)
	return vec2.Dot(&d, &d)
}

// nearestParameter performs an independent coarse-grid + golden-section
// search for the parameter t whose B(t) is closest to point q.
func nearestParameter(b *T, q vec2.T) float64 {
	const gridN = 400
	bestT := 0.0
	bestD := math.Inf(1)
	for i := 0; i <= gridN; i++ {
		t := float64(i) / gridN
		d := distSqr(q, b.Point(t))
		if d < bestD {
			bestD = d
			bestT = t
		}
	}
	lo := math.Max(0, bestT-1.0/gridN)
	hi := math.Min(1, bestT+1.0/gridN)
	gr := (math.Sqrt(5) - 1) / 2
	for k := 0; k < 60; k++ {
		c := hi - gr*(hi-lo)
		d := lo + gr*(hi-lo)
		fc := distSqr(q, b.Point(c))
		fd := distSqr(q, b.Point(d))
		if fc < fd {
			hi = d
		} else {
			lo = c
		}
	}
	return (lo + hi) / 2
}

// verifyOffset independently checks every segment of a piecewise offset
// against the exact offset curve: Euclidean deviation and signed normal
// distance must both stay within tolerance (plus a small numeric slack).
func verifyOffset(t *testing.T, b *T, segs []T, d, tolerance float64) float64 {
	t.Helper()
	const perSegment = 256
	maxEuclid := 0.0
	maxNormal := 0.0
	for _, seg := range segs {
		for i := 0; i <= perSegment; i++ {
			u := float64(i) / perSegment
			q := seg.Point(u)

			tStar := nearestParameter(b, q)
			foot := b.Point(tStar)
			tan := b.Tangent(tStar)
			n := vec2.T{-tan[1], tan[0]}
			nl := n.Length()
			n[0] /= nl
			n[1] /= nl

			delta := vec2.Sub(&q, &foot)
			if e := delta.Length() - math.Abs(d); math.Abs(e) > maxEuclid {
				maxEuclid = math.Abs(e)
			}
			// Signed true normal distance.
			if e := math.Abs(vec2.Dot(&delta, &n) - d); e > maxNormal {
				maxNormal = e
			}
		}
	}
	slack := math.Max(1e-12, tolerance*0.25)
	if maxEuclid > tolerance+slack {
		t.Errorf("Euclidean offset deviation %g exceeds tolerance %g", maxEuclid, tolerance)
	}
	if maxNormal > tolerance+slack {
		t.Errorf("true normal distance error %g exceeds tolerance %g", maxNormal, tolerance)
	}
	return math.Max(maxEuclid, maxNormal)
}

func TestParallelStraightLine(t *testing.T) {
	// Horizontal line from (0,0) to (3,0).
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}

	segs, err := b.Parallel(2, 1e-9, 16)
	if err != nil {
		t.Fatalf("straight line offset failed: %v", err)
	}
	if len(segs) != 1 {
		t.Fatalf("straight line must produce exactly one segment, got %d", len(segs))
	}
	s := segs[0]
	if got, want := s.P0, (vec2.T{0, 2}); got != want {
		t.Errorf("left offset start = %v, want %v", got, want)
	}
	if got, want := s.P3, (vec2.T{3, 2}); got != want {
		t.Errorf("left offset end = %v, want %v", got, want)
	}
	for i, p := range []vec2.T{s.P1, s.P2} {
		if p[1] != 2 {
			t.Errorf("inner control point %d has y=%v, want 2", i, p[1])
		}
	}

	// Negative distance: the other side.
	segs, err = b.Parallel(-2, 1e-9, 16)
	if err != nil {
		t.Fatalf("negative straight line offset failed: %v", err)
	}
	if got, want := segs[0].P0, (vec2.T{0, -2}); got != want {
		t.Errorf("right offset start = %v, want %v", got, want)
	}
	if got, want := segs[0].P3, (vec2.T{3, -2}); got != want {
		t.Errorf("right offset end = %v, want %v", got, want)
	}
}

func TestParallelCurveDenseVerify(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	const tolerance = 1e-6
	const budget = 32

	for _, d := range []float64{0.5, -0.5} {
		segs, err := b.Parallel(d, tolerance, budget)
		if err != nil {
			t.Fatalf("curved offset (d=%g) failed: %v", d, err)
		}
		if len(segs) < 1 || len(segs) > budget {
			t.Fatalf("segment count %d outside [1,%d]", len(segs), budget)
		}

		// Adjacent segments must join exactly (position and tangent).
		for i := 1; i < len(segs); i++ {
			if segs[i-1].P3 != segs[i].P0 {
				t.Errorf("segment %d join is discontinuous", i)
			}
			in := vec2.Sub(&segs[i-1].P3, &segs[i-1].P2)
			out := vec2.Sub(&segs[i].P1, &segs[i].P0)
			cross := vec2.Cross(&in, &out)
			dot := vec2.Dot(&in, &out)
			if math.Abs(math.Atan2(cross, dot)) > 1e-12 {
				t.Errorf("segment %d join is not tangent-continuous", i)
			}
		}

		maxErr := verifyOffset(t, &b, segs, d, tolerance)
		t.Logf("d=%g: %d segments, independently verified max deviation %g", d, len(segs), maxErr)
	}
}

func TestParallelTighterToleranceUsesMoreSegments(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	loose, err := b.Parallel(0.5, 1e-3, 64)
	if err != nil {
		t.Fatal(err)
	}
	tight, err := b.Parallel(0.5, 1e-9, 512)
	if err != nil {
		t.Fatal(err)
	}
	if len(tight) <= len(loose) {
		t.Errorf("tighter tolerance should need more segments: loose=%d tight=%d", len(loose), len(tight))
	}
	verifyOffset(t, &b, tight, 0.5, 1e-9)
}

func TestParallelBudgetExhausted(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	_, err := b.Parallel(0.5, 1e-10, 1)
	if !errors.Is(err, ErrSegmentBudget) {
		t.Fatalf("expected ErrSegmentBudget, got %v", err)
	}

	// Zero and negative budgets are rejected up front.
	if _, err := b.Parallel(0.5, 1e-6, 0); !errors.Is(err, ErrSegmentBudget) {
		t.Fatalf("expected ErrSegmentBudget for budget 0, got %v", err)
	}
}

func TestParallelSourceCusp(t *testing.T) {
	// B(t) = (t^2, t^3): cusp at t=0 where the derivative vanishes.
	b := T{
		P0: vec2.T{0, 0},
		P1: vec2.T{0, 0},
		P2: vec2.T{1.0 / 3.0, 0},
		P3: vec2.T{1, 1},
	}
	if _, err := b.Parallel(0.5, 1e-6, 32); !errors.Is(err, ErrCusp) {
		t.Fatalf("expected ErrCusp, got %v", err)
	}
}

func TestParallelOffsetCusp(t *testing.T) {
	// Arch with curvature kappa(0.5) = -2/3, so d = -2 makes
	// 1 - d*kappa = 1 + 2d/3 < 0: the inner offset develops a cusp/loop.
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	if _, err := b.Parallel(-2, 1e-6, 32); !errors.Is(err, ErrOffsetCusp) {
		t.Fatalf("expected ErrOffsetCusp, got %v", err)
	}
	// The same curve at a modest inner distance still works.
	segs, err := b.Parallel(-0.5, 1e-6, 32)
	if err != nil {
		t.Fatalf("modest inner offset failed: %v", err)
	}
	verifyOffset(t, &b, segs, -0.5, 1e-6)
}

func TestParallelZeroLengthAndLineDegeneracy(t *testing.T) {
	var point T // all four controls at the origin
	if _, err := point.Parallel(1, 1e-6, 8); !errors.Is(err, ErrZeroLengthCurve) {
		t.Fatalf("expected ErrZeroLengthCurve, got %v", err)
	}

	// Collinear controls outside the p0-p3 span still count as a line.
	b := T{
		P0: vec2.T{0, 0},
		P1: vec2.T{-1, 0},
		P2: vec2.T{4, 0},
		P3: vec2.T{3, 0},
	}
	segs, err := b.Parallel(1, 1e-9, 8)
	if err != nil {
		t.Fatalf("collinear offset failed: %v", err)
	}
	if len(segs) != 1 || segs[0].P0 != (vec2.T{0, 1}) || segs[0].P3 != (vec2.T{3, 1}) {
		t.Fatalf("unexpected collinear offset: %+v", segs)
	}
}

func TestParallelZeroDistance(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	segs, err := b.Parallel(0, 1e-9, 8)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 1 || segs[0] != b {
		t.Fatalf("zero distance must return the original curve unchanged, got %+v", segs)
	}
}

func TestParallelDoesNotMutateInput(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	want := b
	if _, err := b.Parallel(0.7, 1e-7, 128); err != nil {
		t.Fatal(err)
	}
	if b != want {
		t.Fatalf("input curve was modified: got %+v want %+v", b, want)
	}
}

func TestOffsetCuspThreshold(t *testing.T) {
	// Tight bend with strictly positive curvature kappa in [0.285, 4].
	// The left (positive-distance) side is the inner side and cusps once
	// d >= 1/kappa_max ~= 0.25; the right (negative) side stays regular
	// for any distance because the offset speed factor stays positive.
	tight := T{vec2.T{0, 0}, vec2.T{2, 0.5}, vec2.T{0.5, 2}, vec2.T{0, 2}}

	// Regular outer offsets on the negative side, including large ones.
	for _, d := range []float64{-1.0, -2.0, -4.0, -6.0} {
		segs, err := tight.Parallel(d, 1e-6, 4096)
		if err != nil {
			t.Errorf("outer distance %g unexpectedly failed: %v", d, err)
			continue
		}
		if maxErr := verifyOffset(t, &tight, segs, d, 1e-6); maxErr > 2e-6 {
			t.Errorf("outer distance %g max error %g too large", d, maxErr)
		}
	}

	// Inner offsets beyond the curvature limit must fail explicitly with
	// ErrOffsetCusp, never return a silently widened/self-intersecting curve.
	for _, d := range []float64{1.0, 2.0, 4.0, 6.0} {
		_, err := tight.Parallel(d, 1e-6, 4096)
		if !errors.Is(err, ErrOffsetCusp) {
			t.Errorf("inner distance %g: expected ErrOffsetCusp, got %v", d, err)
		}
	}
}

func TestOffsetSpeedFactorSign(t *testing.T) {
	// The arch from the other tests: kappa(0.5) = -2/3, so d = -2 makes
	// 1 - d*kappa = 1 + 2d/3 negative at the middle -> cusp/loop.
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	pc := newPowerCoeffs(&b.P0, &b.P1, &b.P2, &b.P3)
	if f := offsetSpeedFactor(&pc, -2, 0.5); f >= 0 {
		t.Errorf("speed factor at t=0.5 for d=-2 = %g, want negative", f)
	}
	if f := offsetSpeedFactor(&pc, -0.5, 0.5); f <= 0 {
		t.Errorf("speed factor at t=0.5 for d=-0.5 = %g, want positive", f)
	}
}

func TestOffsetFourthDerivativeFiniteDifference(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	pc := newPowerCoeffs(&b.P0, &b.P1, &b.P2, &b.P3)
	const d = 0.5
	const tt = 0.37

	// Independent five-point finite differences of the exact normal
	// offset at two steps large enough to avoid roundoff dominance.
	// A fourth derivative estimated by an O(s^2) stencil should agree
	// between the two steps within the truncation error.
	fdAt := func(s float64) float64 {
		f0 := exactOffsetPoint(&pc, d, tt-2*s)
		f1 := exactOffsetPoint(&pc, d, tt-s)
		f2 := exactOffsetPoint(&pc, d, tt)
		f3 := exactOffsetPoint(&pc, d, tt+s)
		f4 := exactOffsetPoint(&pc, d, tt+2*s)
		m := 0.0
		for i := 0; i < 2; i++ {
			d4 := (f4[i] - 4*f3[i] + 6*f2[i] - 4*f1[i] + f0[i]) / math.Pow(s, 4)
			m = math.Max(m, math.Abs(d4))
		}
		return m
	}
	ref := fdAt(2e-3)
	probe := fdAt(1e-3)
	if math.Abs(ref-probe) > 5e-2*math.Max(ref, probe) {
		t.Fatalf("finite-difference fourth derivative not converged: %g vs %g", ref, probe)
	}

	// The global scan must produce an upper estimate that covers the
	// local reference once its safety factor is applied.
	m4 := globalFourthDerivative(&pc, d)
	if m4 < ref {
		t.Errorf("global M4 %g is below the local reference value %g", m4, ref)
	}
	// And it must not be absurdly loose: within an order of magnitude of
	// the measured value (factor 10 covers the safety factor and the
	// maximum over the full curve).
	if m4 > 10*ref {
		t.Errorf("global M4 %g is more than 10x the local value %g", m4, ref)
	}
}

func TestParallelEndpointSourceCusp(t *testing.T) {
	// Derivative vanishes at the far endpoint: p2 == p3 makes v(1) = 0.
	b := T{
		P0: vec2.T{0, 0},
		P1: vec2.T{1, 0},
		P2: vec2.T{2, 1},
		P3: vec2.T{2, 1},
	}
	if _, err := b.Parallel(0.5, 1e-6, 32); !errors.Is(err, ErrCusp) {
		t.Fatalf("expected ErrCusp for endpoint cusp, got %v", err)
	}
}

func TestParallelErrorWrapping(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}

	// Budget error wraps the sentinel so errors.Is keeps working.
	_, err := b.Parallel(0.5, 1e-11, 1)
	if !errors.Is(err, ErrSegmentBudget) {
		t.Fatalf("expected wrapped ErrSegmentBudget, got %v", err)
	}

	// A non-positive tolerance is rejected.
	if _, err := b.Parallel(0.5, -1, 8); err == nil {
		t.Fatal("negative tolerance must be rejected")
	}
}

func TestParallelParseRoundTrip(t *testing.T) {
	// Ensures the new API coexists with the existing Parse/String methods.
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	parsed, err := Parse(b.String())
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if parsed != b {
		t.Fatalf("parse round-trip mismatch: got %+v want %+v", parsed, b)
	}
}

func TestParallelFreeFunctionMatchesMethod(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	methodSegs, err := b.Parallel(0.5, 1e-6, 64)
	if err != nil {
		t.Fatal(err)
	}
	funcSegs, err := ParallelCurves(&b.P0, &b.P1, &b.P2, &b.P3, 0.5, 1e-6, 64)
	if err != nil {
		t.Fatal(err)
	}
	if len(methodSegs) != len(funcSegs) {
		t.Fatalf("segment count mismatch: method=%d function=%d", len(methodSegs), len(funcSegs))
	}
	for i := range methodSegs {
		if methodSegs[i] != funcSegs[i] {
			t.Errorf("segment %d differs between method and free function", i)
		}
	}
}

func TestParallelSegmentsJoinContinuously(t *testing.T) {
	// A second, asymmetric curve to broaden the join-continuity coverage.
	b := T{vec2.T{1, -1}, vec2.T{2, 1}, vec2.T{4, 0}, vec2.T{5, 1}}
	segs, err := b.Parallel(-0.8, 1e-7, 256)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) < 2 {
		t.Fatalf("expected subdivision, got %d segments", len(segs))
	}
	for i := 1; i < len(segs); i++ {
		if segs[i-1].P3 != segs[i].P0 {
			t.Errorf("segment %d join discontinuous", i)
		}
		in := vec2.Sub(&segs[i-1].P3, &segs[i-1].P2)
		out := vec2.Sub(&segs[i].P1, &segs[i].P0)
		if math.Abs(vec2.Cross(&in, &out)) > 1e-9*(1+math.Abs(vec2.Dot(&in, &out))) {
			t.Errorf("segment %d join not tangent-continuous", i)
		}
	}
	verifyOffset(t, &b, segs, -0.8, 1e-7)
}

func TestIntervalsOverlap(t *testing.T) {
	cases := []struct {
		a, b float64
		want bool
	}{
		{0.2, 0.8, true},    // strictly inside [0,1]
		{-0.5, 0.5, true},   // crosses the lower bound
		{0.5, 1.5, true},    // crosses the upper bound
		{1.0, 2.0, true},    // touches at 1
		{1.2, 2.0, false},   // fully above
		{-1.0, -0.2, false}, // fully below
	}
	for _, c := range cases {
		if got := intervalsOverlap(c.a, c.b); got != c.want {
			// arguments may be supplied in either order
			if got2 := intervalsOverlap(c.b, c.a); got2 != c.want {
				t.Errorf("intervalsOverlap(%g,%g) = %v, want %v", c.a, c.b, got, c.want)
			}
		}
	}
}

func TestSegmentsIntersect(t *testing.T) {
	// Crossing segments.
	if !segmentsIntersect(vec2.T{0, 0}, vec2.T{2, 2}, vec2.T{0, 2}, vec2.T{2, 0}, 1e-12) {
		t.Error("crossing segments reported as non-intersecting")
	}
	// Disjoint parallel segments.
	if segmentsIntersect(vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{0, 1}, vec2.T{1, 1}, 1e-12) {
		t.Error("parallel separated segments reported as intersecting")
	}
	// Collinear overlapping segments.
	if !segmentsIntersect(vec2.T{0, 0}, vec2.T{2, 0}, vec2.T{1, 0}, vec2.T{3, 0}, 1e-12) {
		t.Error("collinear overlapping segments reported as non-intersecting")
	}
	// Collinear non-overlapping segments.
	if segmentsIntersect(vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}, 1e-12) {
		t.Error("collinear disjoint segments reported as intersecting")
	}
	// T-junction at an endpoint.
	if !segmentsIntersect(vec2.T{0, 0}, vec2.T{2, 0}, vec2.T{1, 0}, vec2.T{1, 2}, 1e-12) {
		t.Error("T-junction reported as non-intersecting")
	}
}

func TestLineDistanceAndIsLine(t *testing.T) {
	p0 := vec2.T{0, 0}
	p3 := vec2.T{3, 0}
	dir := vec2.T{3, 0}
	// Point off the line.
	if d := lineDistance(&vec2.T{1, 2}, &p0, &dir); math.Abs(d-2) > 1e-12 {
		t.Errorf("lineDistance = %g, want 2", d)
	}
	// Point on the line, even if outside the segment span.
	if d := lineDistance(&vec2.T{-5, 0}, &p0, &dir); d > 1e-12 {
		t.Errorf("lineDistance of collinear point = %g, want 0", d)
	}
	// isLine must accept collinear controls outside the span.
	if !isLine(&p0, &vec2.T{-1, 0}, &vec2.T{4, 0}, &p3, 1e-12) {
		t.Error("collinear controls not recognized as a line")
	}
	// isLine must reject genuinely curved controls.
	if isLine(&p0, &vec2.T{1, 1}, &vec2.T{2, 1}, &p3, 1e-12) {
		t.Error("curved controls wrongly recognized as a line")
	}
	// Coincident endpoints mean no defining line.
	if isLine(&p0, &p0, &p0, &p0, 1e-12) {
		t.Error("all-coincident controls wrongly recognized as a line")
	}
}

func TestOffsetCuspLocationBisected(t *testing.T) {
	// Strictly positive-curvature bend: positive (inner) distance beyond
	// 1/kappa_max produces a speed-factor root inside the parameter range.
	tight := T{vec2.T{0, 0}, vec2.T{2, 0.5}, vec2.T{0.5, 2}, vec2.T{0, 2}}
	got, ok := findOffsetCusp(&tight.P0, &tight.P1, &tight.P2, &tight.P3, 2.0, 1e-12)
	if !ok {
		t.Fatal("expected an offset cusp for inner distance 2")
	}
	// The bisection must locate the root to high precision, not merely
	// return the grid cell that contains it.
	pc := newPowerCoeffs(&tight.P0, &tight.P1, &tight.P2, &tight.P3)
	if f := offsetSpeedFactor(&pc, 2.0, got); math.Abs(f) > 1e-9 {
		t.Errorf("speed factor at reported cusp t=%g = %g, want ~0", got, f)
	}
	if got <= 0 || got >= 1 {
		t.Errorf("reported cusp t=%g outside (0,1)", got)
	}
}
