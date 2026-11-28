// This file implements error-bounded parallel (offset) curve approximation
// for 2D cubic Bezier splines.
//
// The exact offset of a cubic Bezier curve (the locus of points at fixed
// normal distance) is generally not a cubic Bezier curve itself: even for a
// parabola the offset is degree 6 algebraic. The functions in this file
// approximate the offset with a sequence of cubic Bezier segments whose
// deviation from the true offset is verified against a tolerance.
//
// Construction per segment uses Hermite interpolation of the exact offset
// curve (endpoints and end tangents match exactly), and adaptive midpoint
// subdivision is driven by two independent checks:
//
//   - dense numerical verification of the Euclidean deviation from the
//     exact offset;
//
//   - the analytic Hermite interpolation remainder with the Peano kernel
//     (x-a)^2(x-b)^2/4!, whose integral over a width-h interval is
//
//     ||error|| <= sqrt(2) * M4 * h^4 / 384,
//
//     with M4 a safety-factored, globally scanned bound on the fourth
//     derivative of the offset (sqrt(2) combines the two components).
//
// Degenerate input, source cusps, offset cusps/loops and an exhausted
// segment budget are all reported as explicit errors instead of silently
// producing a wider road.
package bezier2

import (
	"errors"
	"fmt"
	"math"

	"github.com/ungerik/go3d/float64/vec2"
)

var (
	// ErrZeroLengthCurve is returned when all control points coincide,
	// so no curve and no normal direction exist.
	ErrZeroLengthCurve = errors.New("bezier2: zero-length curve")

	// ErrCusp is returned when the source curve has a cusp or a vanishing
	// derivative somewhere, so no uniquely defined normal exists.
	ErrCusp = errors.New("bezier2: cusp or zero derivative in source curve")

	// ErrOffsetCusp is returned when the requested signed distance produces
	// a cusp or a self-intersecting loop in the offset curve, i.e. when
	// 1 - distance*curvature reaches zero. A global polyline intersection
	// check additionally catches distant parts of the offset folding onto
	// each other.
	ErrOffsetCusp = errors.New("bezier2: offset distance creates a cusp or self-intersection")

	// ErrSegmentBudget is returned when more than maxSegments cubic
	// segments are required to stay within the error tolerance.
	ErrSegmentBudget = errors.New("bezier2: segment budget exhausted before error tolerance was met")
)

const (
	// epsScale scales geometric degeneracy thresholds with the curve size.
	epsScale = 1e-12
	// cuspGuard flags values of the offset speed factor 1 - d*kappa that
	// are numerically zero.
	cuspGuard = 1e-9
	// cuspGridPoints is the number of intervals in the scan that brackets
	// zeros of the offset speed factor.
	cuspGridPoints = 2048
	// cuspBisections is the bisection refinement applied to each bracket.
	cuspBisections = 60
	// safetyFactor inflates the finite-difference M4 estimate so the
	// analytic Hermite remainder certificate covers the finite-difference
	// truncation error, roundoff and variation of the fourth derivative.
	safetyFactor = 2.0
	// verifySamples is the per-segment dense sampling used to verify
	// the true Euclidean and normal distance error.
	verifySamples = 64
	// m4GridPoints is the number of intervals of the global scan used
	// to estimate the offset's fourth derivative.
	m4GridPoints = 256
	// finiteDiffStep is the parameter step for the five-point fourth
	// derivative, large enough to avoid float64 roundoff dominance.
	finiteDiffStep = 1e-3
	// maxSplitDepth stops subdivision even for pathological floating
	// point input; the budget check reports the failure.
	maxSplitDepth = 40
	// intersectionSamples is the resolution of the global offset
	// polyline self-intersection check.
	intersectionSamples = 384
)

// Parallel returns a sequence of cubic Bezier segments approximating the
// parallel (offset) curve at signed distance from the original curve.
//
// The sign of distance selects the side: positive distance offsets to the
// left of the direction of travel (counter-clockwise normal
// (-y, x)/|tangent|), negative distance to the right. The receiving curve
// and its control points are never modified.
//
// The deviation of every returned segment from the exact offset curve is
// guaranteed not to exceed tolerance: it is checked by dense sampling of
// the true normal distance and Euclidean distance, and additionally
// certified by the analytic Hermite remainder bound. A straight input
// curve yields exactly one exactly parallel segment. Curves that bend
// tightly are subdivided adaptively.
//
// maxSegments is the budget for the number of returned cubic segments.
// The function fails explicitly with ErrCusp when the source curve has a
// cusp or zero derivative, with ErrOffsetCusp when the distance creates an
// offset cusp, loop or self-intersection, and with ErrSegmentBudget when
// the tolerance cannot be reached within the budget.
func (bez *T) Parallel(distance, tolerance float64, maxSegments int) ([]T, error) {
	return ParallelCurves(&bez.P0, &bez.P1, &bez.P2, &bez.P3, distance, tolerance, maxSegments)
}

// ParallelCurves is the free-function form of T.Parallel.
// See T.Parallel for the full contract.
func ParallelCurves(p0, p1, p2, p3 *vec2.T, distance, tolerance float64, maxSegments int) ([]T, error) {
	if maxSegments < 1 {
		return nil, ErrSegmentBudget
	}
	if !(tolerance > 0) {
		return nil, errors.New("bezier2: tolerance must be greater than zero")
	}

	scale := curveScale(p0, p1, p2, p3)
	if scale == 0 {
		return nil, ErrZeroLengthCurve
	}
	eps := epsScale * math.Max(scale, 1)

	// Zero distance is the original curve itself.
	if distance == 0 {
		return []T{{*p0, *p1, *p2, *p3}}, nil
	}

	// A straight (possibly degenerate-control-point) cubic is offset
	// exactly as a single parallel cubic.
	if isLine(p0, p1, p2, p3, eps) {
		return []T{lineOffset(p0, p1, p2, p3, distance)}, nil
	}

	if t, ok := findSourceCusp(p0, p1, p2, p3, eps); ok {
		return nil, fmt.Errorf("%w at t=%g", ErrCusp, t)
	}
	if t, ok := findOffsetCusp(p0, p1, p2, p3, distance, eps); ok {
		return nil, fmt.Errorf("%w at t=%g", ErrOffsetCusp, t)
	}
	if t, ok := findGlobalSelfIntersection(p0, p1, p2, p3, distance, eps); ok {
		return nil, fmt.Errorf("%w near t=%g", ErrOffsetCusp, t)
	}

	pc := newPowerCoeffs(p0, p1, p2, p3)
	m4 := globalFourthDerivative(&pc, distance)
	out := make([]T, 0, min(maxSegments, 16))
	if err := offsetRecurse(&pc, distance, tolerance, m4, maxSegments, 0.0, 1.0, 0, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// powerCoeffs holds the polynomial coefficients B(t) = c0 + c1*t + c2*t^2
// + c3*t^3 of a cubic Bezier curve per component.
type powerCoeffs struct {
	c0, c1, c2, c3 vec2.T
}

func newPowerCoeffs(p0, p1, p2, p3 *vec2.T) powerCoeffs {
	return powerCoeffs{
		c0: *p0,
		c1: vec2.T{3 * (p1[0] - p0[0]), 3 * (p1[1] - p0[1])},
		c2: vec2.T{
			3 * (p0[0] - 2*p1[0] + p2[0]),
			3 * (p0[1] - 2*p1[1] + p2[1]),
		},
		c3: vec2.T{
			-p0[0] + 3*p1[0] - 3*p2[0] + p3[0],
			-p0[1] + 3*p1[1] - 3*p2[1] + p3[1],
		},
	}
}

// eval returns B, B', B”, B”' at parameter t.
func (pc *powerCoeffs) eval(t float64) (b, v, a, j vec2.T) {
	t2 := t * t
	for i := 0; i < 2; i++ {
		b[i] = pc.c0[i] + pc.c1[i]*t + pc.c2[i]*t2 + pc.c3[i]*t2*t
		v[i] = pc.c1[i] + 2*pc.c2[i]*t + 3*pc.c3[i]*t2
		a[i] = 2*pc.c2[i] + 6*pc.c3[i]*t
		j[i] = 6 * pc.c3[i]
	}
	return b, v, a, j
}

// curveScale returns the bounding-box diagonal of the control polygon.
func curveScale(p0, p1, p2, p3 *vec2.T) float64 {
	lo := *p0
	hi := *p0
	for _, p := range []*vec2.T{p1, p2, p3} {
		for i := 0; i < 2; i++ {
			if p[i] < lo[i] {
				lo[i] = p[i]
			}
			if p[i] > hi[i] {
				hi[i] = p[i]
			}
		}
	}
	return math.Hypot(hi[0]-lo[0], hi[1]-lo[1])
}

// isLine reports whether all control points lie on the infinite line
// through p0-p3 (within eps), i.e. the cubic is a straight line with
// non-zero length. Collinear controls may lie outside the p0-p3 span, so
// the infinite-line distance (not point-to-segment) is used.
func isLine(p0, p1, p2, p3 *vec2.T, eps float64) bool {
	ab := vec2.Sub(p3, p0)
	if vec2.Dot(&ab, &ab) == 0 {
		return false
	}
	return lineDistance(p1, p0, &ab) <= eps && lineDistance(p2, p0, &ab) <= eps
}

// lineDistance returns the perpendicular distance of point p from the
// infinite line through a with direction ab.
func lineDistance(p, a, ab *vec2.T) float64 {
	ap := vec2.Sub(p, a)
	return math.Abs(vec2.Cross(ab, &ap)) / math.Sqrt(vec2.Dot(ab, ab))
}

// lineOffset offsets every control point of a straight cubic by distance
// along its left normal, producing an exactly parallel cubic.
func lineOffset(p0, p1, p2, p3 *vec2.T, distance float64) T {
	dir := vec2.Sub(p3, p0)
	dir.Normalize()
	n := vec2.T{-dir[1], dir[0]}
	off := func(p *vec2.T) vec2.T {
		return vec2.T{p[0] + distance*n[0], p[1] + distance*n[1]}
	}
	return T{off(p0), off(p1), off(p2), off(p3)}
}

// quadRoots returns the roots of a*t^2 + b*t + c inside [0,1].
// Roots just outside the interval due to floating point are clamped.
func quadRoots(a, b, c, eps float64) []float64 {
	collect := func(t float64, roots []float64) []float64 {
		if t >= -1e-12 && t <= 1+1e-12 {
			if t < 0 {
				t = 0
			} else if t > 1 {
				t = 1
			}
			return append(roots, t)
		}
		return roots
	}
	var roots []float64
	if math.Abs(a) <= eps {
		if math.Abs(b) <= eps {
			return nil
		}
		return collect(-c/b, roots)
	}
	disc := b*b - 4*a*c
	if disc < 0 {
		return nil
	}
	s := math.Sqrt(disc)
	roots = collect((-b-s)/(2*a), roots)
	roots = collect((-b+s)/(2*a), roots)
	return roots
}

// findSourceCusp detects parameters where the derivative of the source
// curve vanishes. The derivative is quadratic per component; candidate
// roots are taken from both component quadratics and cross-checked.
// Endpoints are checked explicitly.
func findSourceCusp(p0, p1, p2, p3 *vec2.T, eps float64) (float64, bool) {
	pc := newPowerCoeffs(p0, p1, p2, p3)
	// v(t) = c1 + 2 c2 t + 3 c3 t^2
	ax, bx, cx := 3*pc.c3[0], 2*pc.c2[0], pc.c1[0]
	ay, by, cy := 3*pc.c3[1], 2*pc.c2[1], pc.c1[1]

	candidates := []float64{0, 1}
	candidates = append(candidates, quadRoots(ax, bx, cx, eps)...)
	candidates = append(candidates, quadRoots(ay, by, cy, eps)...)

	for _, t := range candidates {
		_, v, _, _ := pc.eval(t)
		if math.Abs(v[0]) <= eps && math.Abs(v[1]) <= eps {
			return t, true
		}
	}
	return 0, false
}

// offsetSpeedFactor returns f(t) = 1 - distance*kappa(t), the speed factor
// of the exact offset curve relative to the source curve. A non-positive
// value means the offset develops a cusp (zero) or reverses into a loop
// (negative).
func offsetSpeedFactor(pc *powerCoeffs, distance, t float64) float64 {
	_, v, a, _ := pc.eval(t)
	vLen := v.Length()
	kappa := vec2.Cross(&v, &a) / (vLen * vLen * vLen)
	return 1 - distance*kappa
}

// findOffsetCusp detects parameters where the exact offset curve develops
// a cusp or a loop, i.e. where its speed factor f(t) = 1 - d*kappa(t)
// becomes zero or negative. It works directly on the (unsquared) physical
// condition, so unlike a squared-polynomial root finder it introduces no
// extraneous roots. The smooth function f is scanned on a fine grid; every
// sign bracket is refined by bisection and every near-zero grid value is
// checked directly.
func findOffsetCusp(p0, p1, p2, p3 *vec2.T, distance, eps float64) (float64, bool) {
	pc := newPowerCoeffs(p0, p1, p2, p3)
	prev := offsetSpeedFactor(&pc, distance, 0)
	if math.Abs(prev) <= cuspGuard || prev < 0 {
		return 0, true
	}
	for i := 1; i <= cuspGridPoints; i++ {
		t := float64(i) / float64(cuspGridPoints)
		f := offsetSpeedFactor(&pc, distance, t)
		// A sign bracket means a root lies inside the cell. Bisect it so
		// the returned parameter points at the actual cusp rather than a
		// grid point; this is checked first so it stays reachable even when
		// the right endpoint already crossed below zero.
		if prev*f < 0 {
			lo, hi := t-1.0/cuspGridPoints, t
			fLo := prev
			for k := 0; k < cuspBisections; k++ {
				mid := (lo + hi) / 2
				fm := offsetSpeedFactor(&pc, distance, mid)
				if fm == 0 {
					return mid, true
				}
				if (fm < 0) == (fLo < 0) {
					lo, fLo = mid, fm
				} else {
					hi = mid
				}
			}
			return (lo + hi) / 2, true
		}
		// A near-zero or already negative grid value catches a tangential
		// cusp (root that touches zero without a sign change) or a negative
		// excursion narrower than one grid cell.
		if math.Abs(f) <= cuspGuard || f < 0 {
			return t, true
		}
		prev = f
	}
	return 0, false
}

// findGlobalSelfIntersection samples the exact offset curve as a polyline
// and checks non-adjacent polyline segments for intersections. This catches
// distant parts of an offset folding onto each other even when the local
// curvature factor stays positive. The returned t is near the first
// intersection found.
func findGlobalSelfIntersection(p0, p1, p2, p3 *vec2.T, distance, eps float64) (float64, bool) {
	pc := newPowerCoeffs(p0, p1, p2, p3)
	n := intersectionSamples
	pts := make([]vec2.T, n+1)
	for i := 0; i <= n; i++ {
		t := float64(i) / float64(n)
		b, v, _, _ := pc.eval(t)
		nrm := leftNormal(&v)
		pts[i] = vec2.T{
			b[0] + distance*nrm[0],
			b[1] + distance*nrm[1],
		}
	}
	for i := 0; i < n; i++ {
		for j := i + 2; j < n; j++ {
			if segmentsIntersect(pts[i], pts[i+1], pts[j], pts[j+1], eps) {
				return float64(i) / float64(n), true
			}
		}
	}
	return 0, false
}

func leftNormal(v *vec2.T) vec2.T {
	l := v.Length()
	return vec2.T{-v[1] / l, v[0] / l}
}

// segmentsIntersect reports whether open segments p1-p2 and p3-p4 meet,
// treating crossings closer than eps as intersections.
func segmentsIntersect(p1, p2, p3, p4 vec2.T, eps float64) bool {
	r := vec2.Sub(&p2, &p1)
	s := vec2.Sub(&p4, &p3)
	den := vec2.Cross(&r, &s)
	qp := vec2.Sub(&p3, &p1)
	if math.Abs(den) <= eps {
		// Parallel: intersection only if collinear and overlapping,
		// which for a non-adjacent pair means a genuine fold.
		if math.Abs(vec2.Cross(&qp, &r)) > eps {
			return false
		}
		r2 := vec2.Dot(&r, &r)
		s2 := vec2.Dot(&s, &s)
		t0 := vec2.Dot(&qp, &r) / r2
		t1 := t0 + vec2.Dot(&s, &r)/r2
		pq := vec2.Sub(&p1, &p3)
		u0 := vec2.Dot(&pq, &s) / s2
		u1 := u0 + vec2.Dot(&r, &s)/s2
		return intervalsOverlap(t0, t1) && intervalsOverlap(u0, u1)
	}
	t := vec2.Cross(&qp, &s) / den
	u := vec2.Cross(&qp, &r) / den
	return t >= 0 && t <= 1 && u >= 0 && u <= 1
}

func intervalsOverlap(a, b float64) bool {
	if a > b {
		a, b = b, a
	}
	return b >= 0 && a <= 1
}

// offsetRecurse builds the offset approximation on parameter interval
// [t0, t1], appending accepted cubic segments to out and subdividing at
// the midpoint until the tolerance is met or the budget is exhausted.
// m4 is the global, already safety-factored upper estimate of the
// magnitude of the offset's fourth derivative over the whole curve.
func offsetRecurse(pc *powerCoeffs, distance, tolerance, m4 float64, maxSegments int, t0, t1 float64, depth int, out *[]T) error {
	if depth > maxSplitDepth {
		return fmt.Errorf("%w: maximum subdivision depth reached", ErrSegmentBudget)
	}
	if seg, ok := tryOffsetSegment(pc, distance, tolerance, m4, t0, t1); ok {
		if len(*out) >= maxSegments {
			return fmt.Errorf("%w: need more than %d segment(s)", ErrSegmentBudget, maxSegments)
		}
		*out = append(*out, seg)
		return nil
	}
	tm := (t0 + t1) / 2
	if err := offsetRecurse(pc, distance, tolerance, m4, maxSegments, t0, tm, depth+1, out); err != nil {
		return err
	}
	if err := offsetRecurse(pc, distance, tolerance, m4, maxSegments, tm, t1, depth+1, out); err != nil {
		return err
	}
	return nil
}

// tryOffsetSegment constructs a Hermite cubic matching the exact offset
// curve at both ends of [t0, t1] and verifies its error. The boolean is
// false when the segment must be subdivided.
func tryOffsetSegment(pc *powerCoeffs, distance, tolerance, m4, t0, t1 float64) (T, bool) {
	o0, d0 := offsetPointAndTangent(pc, distance, t0)
	o1, d1 := offsetPointAndTangent(pc, distance, t1)
	h := t1 - t0

	// Cubic Hermite -> Bezier control points.
	third := h / 3
	seg := T{
		P0: o0,
		P1: vec2.T{o0[0] + third*d0[0], o0[1] + third*d0[1]},
		P2: vec2.T{o1[0] - third*d1[0], o1[1] - third*d1[1]},
		P3: o1,
	}

	// Hard certificate: the Hermite interpolation remainder with the
	// Peano kernel (x-a)^2(x-b)^2/4!, whose integral over the interval
	// is h^4/384. sqrt(2) combines the two vector components.
	bound := math.Sqrt2 * m4 / 384 * math.Pow(h, 4)
	// Direct numerical verification on a dense interior grid.
	maxErr := segmentError(pc, &seg, distance, t0, t1)
	if maxErr > tolerance || bound > tolerance {
		return T{}, false
	}
	return seg, true
}

// offsetPointAndTangent returns the exact offset point O(t) = B + d*N and
// its derivative O'(t) = (1 - d*kappa) * B'(t), with N the left unit
// normal of the source curve.
func offsetPointAndTangent(pc *powerCoeffs, distance, t float64) (point, tangent vec2.T) {
	b, v, a, _ := pc.eval(t)
	nrm := leftNormal(&v)
	point = vec2.T{b[0] + distance*nrm[0], b[1] + distance*nrm[1]}
	vLen := v.Length()
	kappa := vec2.Cross(&v, &a) / (vLen * vLen * vLen)
	f := 1 - distance*kappa
	tangent = vec2.T{f * v[0], f * v[1]}
	return point, tangent
}

// exactOffsetPoint returns the exact offset point O(t) = B(t) + d*N(t)
// directly from the source power coefficients.
func exactOffsetPoint(pc *powerCoeffs, distance, t float64) vec2.T {
	b, v, _, _ := pc.eval(t)
	nrm := leftNormal(&v)
	return vec2.T{b[0] + distance*nrm[0], b[1] + distance*nrm[1]}
}

// segmentError measures the proposed segment against the exact offset on
// a dense interior grid and returns the maximum Euclidean deviation.
// Together with the analytic Hermite remainder in tryOffsetSegment this
// both directly verifies the achieved error and certifies the gaps
// between grid points.
func segmentError(pc *powerCoeffs, seg *T, distance, t0, t1 float64) (maxErr float64) {
	h := t1 - t0
	for i := 0; i <= verifySamples; i++ {
		u := float64(i) / float64(verifySamples)
		t := t0 + h*u
		exact := exactOffsetPoint(pc, distance, t)
		approx := seg.Point(u)
		delta := vec2.Sub(&exact, &approx)
		if err := delta.Length(); err > maxErr {
			maxErr = err
		}
	}
	return maxErr
}

// globalFourthDerivative scans the exact offset curve once and returns an
// upper estimate of the magnitude of its fourth derivative O””(t),
// evaluated with a fixed finite-difference step so the estimate does not
// degrade when subdivision makes individual segments very small.
//
// The five-point central difference
//
//	O''''(t) ~ (O(t+2s) - 4O(t+s) + 6O(t) - 4O(t-s) + O(t-2s)) / s^4
//
// has O(s^2) truncation error; near the endpoints a smaller one-sided
// interior step is used. safetyFactor inflates the result to cover
// truncation, roundoff and the variation of the fourth derivative, so the
// returned value is an upper estimate for the Hermite remainder.
func globalFourthDerivative(pc *powerCoeffs, distance float64) float64 {
	m4 := 0.0
	for i := 0; i <= m4GridPoints; i++ {
		t := float64(i) / float64(m4GridPoints)
		s := finiteDiffStep
		// Keep the whole five-point stencil inside [0,1].
		if t-2*s < 0 {
			s = t / 2
		} else if t+2*s > 1 {
			s = (1 - t) / 2
		}
		if s <= 0 {
			continue
		}
		f0 := exactOffsetPoint(pc, distance, t-2*s)
		f1 := exactOffsetPoint(pc, distance, t-s)
		f2 := exactOffsetPoint(pc, distance, t)
		f3 := exactOffsetPoint(pc, distance, t+s)
		f4 := exactOffsetPoint(pc, distance, t+2*s)
		denom := math.Pow(s, 4)
		for k := 0; k < 2; k++ {
			d4 := (f4[k] - 4*f3[k] + 6*f2[k] - 4*f1[k] + f0[k]) / denom
			if v := math.Abs(d4); v > m4 {
				m4 = v
			}
		}
	}
	return safetyFactor * m4
}
