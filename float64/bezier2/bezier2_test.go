package bezier2

import (
	"errors"
	"math"
	"testing"

	"github.com/ungerik/go3d/float64/vec2"
)

func TestPoint(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	if got, want := b.Point(0), (vec2.T{0, 0}); got != want {
		t.Errorf("cubic bezier point at t=0 failed, got %v, want %v", got, want)
	}
	if got, want := b.Point(1), (vec2.T{3, 0}); got != want {
		t.Errorf("cubic bezier point at t=1 failed, got %v, want %v", got, want)
	}
	if got, want := b.Point(0.5), (vec2.T{1.5, 0.75}); got != want {
		t.Errorf("cubic bezier point at t=0.5 failed, got %v, want %v", got, want)
	}
	if got, want := b.Point(0.25), (vec2.T{0.75, 0.5625}); got != want {
		t.Errorf("cubic bezier point at t=0.25 failed, got %v, want %v", got, want)
	}
	if got, want := b.Point(0.75), (vec2.T{2.25, 0.5625}); got != want {
		t.Errorf("cubic bezier point at t=0.75 failed, got %v, want %v", got, want)
	}
}

func TestTangent(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	if got, want := b.Tangent(0), (vec2.T{3, 3}); got != want {
		t.Errorf("cubic bezier tangent at t=0 failed, got %v, want %v", got, want)
	}
	if got, want := b.Tangent(1), (vec2.T{3, -3}); got != want {
		t.Errorf("cubic bezier tangent at t=1 failed, got %v, want %v", got, want)
	}
	if got, want := b.Tangent(0.5), (vec2.T{3, 0}); got != want {
		t.Errorf("cubic bezier tangent at t=0.5 failed, got %v, want %v", got, want)
	}
	if got, want := b.Tangent(0.25), (vec2.T{3, 1.5}); got != want {
		t.Errorf("cubic bezier tangent at t=0.25 failed, got %v, want %v", got, want)
	}
	if got, want := b.Tangent(0.75), (vec2.T{3, -1.5}); got != want {
		t.Errorf("cubic bezier tangent at t=0.75 failed, got %v, want %v", got, want)
	}
}

func TestClosestPointLine(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&vec2.T{1.5, 2})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	const tol = 1e-9
	if want := 0.5; math.Abs(gotT-want) > tol {
		t.Errorf("closest point parameter, got %v, want %v", gotT, want)
	}
	if want := (vec2.T{1.5, 0}); !vecApproxEqual(gotPoint, want, tol) {
		t.Errorf("closest point, got %v, want %v", gotPoint, want)
	}
	if want := 2.0; math.Abs(gotDist-want) > tol {
		t.Errorf("closest point distance, got %v, want %v", gotDist, want)
	}
}

func TestClosestPointEndPoints(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}
	// Closest to the end point.
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&vec2.T{5, 0})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotT != 1 || gotPoint != (vec2.T{3, 0}) || gotDist != 2 {
		t.Errorf("closest to (5,0): got t=%v p=%v d=%v, want t=1 p=(3,0) d=2", gotT, gotPoint, gotDist)
	}
	// Closest to the start point.
	gotT, gotPoint, gotDist, err = b.ClosestPoint(&vec2.T{-1, 0})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotT != 0 || gotPoint != (vec2.T{0, 0}) || gotDist != 1 {
		t.Errorf("closest to (-1,0): got t=%v p=%v d=%v, want t=0 p=(0,0) d=1", gotT, gotPoint, gotDist)
	}
}

// TestClosestPointGlobalMinimum uses a curve where the first local minimum
// of the distance (near t=0.259, distance ~0.347) is not the global one
// (near t=0.790, distance ~0.00654).
func TestClosestPointGlobalMinimum(t *testing.T) {
	b := T{vec2.T{-1, 0}, vec2.T{1, 2}, vec2.T{-1, 2}, vec2.T{1, 0}}
	q := vec2.T{0.2, 1}
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&q)
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	const tol = 1e-9
	if want := 0.789619254734; math.Abs(gotT-want) > tol {
		t.Errorf("closest point parameter, got %v, want %v", gotT, want)
	}
	if want := (vec2.T{0.19434451228292132, 0.9967241237250482}); !vecApproxEqual(gotPoint, want, tol) {
		t.Errorf("closest point, got %v, want %v", gotPoint, want)
	}
	if want := 0.006535740714; math.Abs(gotDist-want) > tol {
		t.Errorf("closest point distance, got %v, want %v", gotDist, want)
	}
	if gotT < 0.5 {
		t.Errorf("returned the first local minimum at t=%v instead of the global one", gotT)
	}
	// Cross-check against dense sampling: no sampled point may be
	// noticeably closer than the returned one.
	const n = 10000
	for i := 0; i <= n; i++ {
		p := b.Point(float64(i) / n)
		if d := p.Sub(&q).Length(); d < gotDist-1e-3 {
			t.Fatalf("sampled point at t=%v is closer: %v < %v", float64(i)/n, d, gotDist)
		}
	}
}

// TestClosestPointEquidistantMinima uses a symmetric curve and query point
// with two equally close minima; the one with the smaller t must win.
func TestClosestPointEquidistantMinima(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 1}, vec2.T{2, 1}, vec2.T{3, 0}}
	q := vec2.T{1.5, -1}
	gotT, _, gotDist, err := b.ClosestPoint(&q)
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	const tol = 1e-9
	wantT := (1 - 1/math.Sqrt(3)) / 2
	if math.Abs(gotT-wantT) > tol {
		t.Errorf("closest point parameter, got %v, want %v (the smaller of the two symmetric minima)", gotT, wantT)
	}
	if want := math.Sqrt(3); math.Abs(gotDist-want) > tol {
		t.Errorf("closest point distance, got %v, want %v", gotDist, want)
	}
	// The mirrored parameter must be equally far away.
	mirror := b.Point(1 - gotT)
	if d := mirror.Sub(&q).Length(); math.Abs(d-gotDist) > tol {
		t.Errorf("mirrored minimum distance %v differs from %v", d, gotDist)
	}
}

func TestClosestPointDegenerate(t *testing.T) {
	// All control points coincide.
	b := T{vec2.T{2, 3}, vec2.T{2, 3}, vec2.T{2, 3}, vec2.T{2, 3}}
	gotT, gotPoint, gotDist, err := b.ClosestPoint(&vec2.T{5, 7})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotT != 0 || gotPoint != (vec2.T{2, 3}) || gotDist != 5 {
		t.Errorf("degenerate curve: got t=%v p=%v d=%v, want t=0 p=(2,3) d=5", gotT, gotPoint, gotDist)
	}
	// Query point on the degenerate curve.
	_, _, gotDist, err = b.ClosestPoint(&vec2.T{2, 3})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if gotDist != 0 {
		t.Errorf("degenerate curve on query: got d=%v, want 0", gotDist)
	}
	// Three coinciding control points: still a straight line, but with
	// non-uniform parameterization B(t) = (3 t^3, 0).
	l := T{vec2.T{0, 0}, vec2.T{0, 0}, vec2.T{0, 0}, vec2.T{3, 0}}
	gotT, gotPoint, gotDist, err = l.ClosestPoint(&vec2.T{1.5, 2})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	const tol = 1e-9
	if want := math.Pow(0.5, 1.0/3.0); math.Abs(gotT-want) > tol {
		t.Errorf("closest point parameter, got %v, want %v", gotT, want)
	}
	if want := (vec2.T{1.5, 0}); !vecApproxEqual(gotPoint, want, tol) {
		t.Errorf("closest point, got %v, want %v", gotPoint, want)
	}
	if want := 2.0; math.Abs(gotDist-want) > tol {
		t.Errorf("closest point distance, got %v, want %v", gotDist, want)
	}
}

func TestClosestPointNonFinite(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}
	queries := []vec2.T{
		{math.NaN(), 0},
		{0, math.NaN()},
		{math.Inf(1), 0},
		{0, math.Inf(-1)},
	}
	for _, q := range queries {
		if _, _, _, err := b.ClosestPoint(&q); !errors.Is(err, ErrNonFinite) {
			t.Errorf("query %v: got err=%v, want ErrNonFinite", q, err)
		}
	}
	for _, bad := range []vec2.T{{math.NaN(), 0}, {math.Inf(-1), 0}} {
		curve := T{vec2.T{0, 0}, bad, vec2.T{2, 0}, vec2.T{3, 0}}
		if _, _, _, err := curve.ClosestPoint(&vec2.T{1, 1}); !errors.Is(err, ErrNonFinite) {
			t.Errorf("control point %v: got err=%v, want ErrNonFinite", bad, err)
		}
	}
	// A non-finite tolerance falls back to the default precision.
	if _, _, _, err := ClosestPoint(&b.P0, &b.P1, &b.P2, &b.P3, &vec2.T{1.5, 2}, math.NaN()); err != nil {
		t.Errorf("NaN tolerance: got err=%v, want nil", err)
	}
}

func TestClosestPointExtremeCoordinates(t *testing.T) {
	// A scaled-up version of the line test: relative precision must hold.
	const s = 1e150
	b := T{vec2.T{0, 0}, vec2.T{s, 0}, vec2.T{2 * s, 0}, vec2.T{3 * s, 0}}
	gotT, _, gotDist, err := b.ClosestPoint(&vec2.T{1.5 * s, 2 * s})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if math.Abs(gotT-0.5) > 1e-9 {
		t.Errorf("huge coordinates: got t=%v, want 0.5", gotT)
	}
	if rel := math.Abs(gotDist-2*s) / (2 * s); rel > 1e-9 {
		t.Errorf("huge coordinates: got d=%v, want %v (rel err %v)", gotDist, 2*s, rel)
	}
	// A scaled-down version.
	const tiny = 1e-150
	b2 := T{vec2.T{0, 0}, vec2.T{tiny, 0}, vec2.T{2 * tiny, 0}, vec2.T{3 * tiny, 0}}
	gotT, _, gotDist, err = b2.ClosestPoint(&vec2.T{1.5 * tiny, 2 * tiny})
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if math.Abs(gotT-0.5) > 1e-9 {
		t.Errorf("tiny coordinates: got t=%v, want 0.5", gotT)
	}
	if rel := math.Abs(gotDist-2*tiny) / (2 * tiny); rel > 1e-9 {
		t.Errorf("tiny coordinates: got d=%v, want %v (rel err %v)", gotDist, 2*tiny, rel)
	}
	// Coordinates too far apart to represent the curve coefficients:
	// must return a stable error instead of a garbage result.
	huge := T{vec2.T{-math.MaxFloat64, 0}, vec2.T{0, 0}, vec2.T{0, 0}, vec2.T{math.MaxFloat64, 0}}
	if _, _, _, err := huge.ClosestPoint(&vec2.T{0, 0}); !errors.Is(err, ErrOverflow) {
		t.Errorf("overflowing curve: got err=%v, want ErrOverflow", err)
	}
}

func TestClosestPointTolerance(t *testing.T) {
	b := T{vec2.T{0, 0}, vec2.T{1, 0}, vec2.T{2, 0}, vec2.T{3, 0}}
	// A coarse explicit tolerance still finds the right minimum.
	gotT, _, gotDist, err := ClosestPoint(&b.P0, &b.P1, &b.P2, &b.P3, &vec2.T{1.5, 2}, 1e-3)
	if err != nil {
		t.Fatalf("ClosestPoint failed: %v", err)
	}
	if math.Abs(gotT-0.5) > 1e-3 {
		t.Errorf("coarse tolerance: got t=%v, want 0.5 +- 1e-3", gotT)
	}
	if math.Abs(gotDist-2) > 1e-6 {
		t.Errorf("coarse tolerance: got d=%v, want 2", gotDist)
	}
}

func vecApproxEqual(a, b vec2.T, tol float64) bool {
	return math.Abs(a[0]-b[0]) <= tol && math.Abs(a[1]-b[1]) <= tol
}
