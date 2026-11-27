// Package bezier2 contains functions for 2D cubic Bezier splines.
// See: http://en.wikipedia.org/wiki/B%C3%A9zier_curve
package bezier2

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/ungerik/go3d/vec2"
)

// ErrNonFinite is returned when a control point or the query point
// contains NaN or infinite components.
var ErrNonFinite = errors.New("bezier2: non-finite input")

// defaultClosestPointTolerance is the parameter precision used by
// T.ClosestPoint when no explicit tolerance is given.
const defaultClosestPointTolerance = 1e-6

// T holds the data to define a cubic bezier spline.
type T struct {
	P0, P1, P2, P3 vec2.T
}

// Parse parses T from a string. See also String()
func Parse(s string) (r T, err error) {
	_, err = fmt.Sscan(s,
		&r.P0[0], &r.P0[1],
		&r.P1[0], &r.P1[1],
		&r.P2[0], &r.P2[1],
		&r.P3[0], &r.P3[1],
	)
	return r, err
}

// String formats T as string. See also Parse().
func (bez *T) String() string {
	return fmt.Sprintf("%s %s %s %s",
		bez.P0.String(), bez.P1.String(),
		bez.P2.String(), bez.P3.String(),
	)
}

// Point returns a point on a cubic bezier spline at t (0,1).
func (bez *T) Point(t float32) vec2.T {
	return Point(&bez.P0, &bez.P1, &bez.P2, &bez.P3, t)
}

// Tangent returns a tangent on a cubic bezier spline at t (0,1).
func (bez *T) Tangent(t float32) vec2.T {
	return Tangent(&bez.P0, &bez.P1, &bez.P2, &bez.P3, t)
}

// Length returns the length of a cubic bezier spline from A.Point to t (0,1).
func (bez *T) Length(t float32) float32 {
	return Length(&bez.P0, &bez.P1, &bez.P2, &bez.P3, t)
}

// ClosestPoint returns the parameter t in [0, 1] of the point on the spline
// closest to p, that point, and its distance to p.
// All interior minima and both end points are considered, so the result is
// the global closest point, not the first local minimum. If several points
// are equally close, the one with the smallest t is returned.
// An error is returned for non-finite input.
func (bez *T) ClosestPoint(p *vec2.T) (t float32, point vec2.T, dist float32, err error) {
	return ClosestPoint(&bez.P0, &bez.P1, &bez.P2, &bez.P3, p, defaultClosestPointTolerance)
}

// Point returns a point on a cubic bezier spline at t (0,1).
func Point(p0, p1, p2, p3 *vec2.T, t float32) vec2.T {
	t1 := 1.0 - t

	f := t1 * t1 * t1
	result := p0.Scaled(f)

	f = 3.0 * t1 * t1 * t
	p1f := p1.Scaled(f)
	result.Add(&p1f)

	f = 3.0 * t1 * t * t
	p2f := p2.Scaled(f)
	result.Add(&p2f)

	f = t * t * t
	p3f := p3.Scaled(f)
	result.Add(&p3f)

	return result
}

// Tangent returns a tangent on a cubic bezier spline at t (0,1).
func Tangent(p0, p1, p2, p3 *vec2.T, t float32) vec2.T {
	t1 := 1.0 - t

	f := 3.0 * t1 * t1
	p1f := vec2.Sub(p1, p0)
	result := p1f.Scaled(f)

	f = 6.0 * t1 * t
	p2f := vec2.Sub(p2, p1)
	p2f.Scale(f)
	result.Add(&p2f)

	f = 3.0 * t * t
	p3f := vec2.Sub(p3, p2)
	p3f.Scale(f)
	result.Add(&p3f)

	if result[0] == 0 && result[1] == 0 {
		fmt.Printf("zero tangent!  p0=%v, p1=%v, p2=%v, p3=%v, t=%v\n", p0, p1, p2, p3, t)
		panic("zero tangent of bezier2")
	}

	return result
}

// Length returns the length of a cubic bezier spline from p0 to t (0,1).
func Length(p0, p1, p2, p3 *vec2.T, t float32) float32 {
	sqrT := t * t
	t1 := sqrT * 0.5
	t2 := sqrT * t * 1.0 / 3.0
	t3 := sqrT*sqrT + 1.0/4.0

	f := 2*t3 - 3*t2 + t
	result := p0.Scaled(f)

	f = t3 - 2*t2 + t1
	tAf := p1.Scaled(f)
	result.Add(&tAf)

	f = t3 - t2
	tBf := p3.Scaled(f)
	result.Add(&tBf)

	f = -2*t3 + 3*t2
	pBf := p2.Scaled(f)
	result.Add(&pBf)

	return result.Length()
}

// ClosestPoint returns the parameter t in [0, 1] of the point on the spline
// closest to p, that point, and its distance to p.
// tol is the desired precision of the returned parameter t; if tol <= 0
// (or not finite) a default precision is used.
// All interior minima and both end points are considered, so the result is
// the global closest point, not the first local minimum. If several points
// are equally close, the one with the smallest t is returned.
// An error is returned for non-finite input.
// The result matches the float64 bezier2 package within float32 precision.
func ClosestPoint(p0, p1, p2, p3, p *vec2.T, tol float32) (bestT float32, bestPoint vec2.T, bestDist float32, err error) {
	for _, v := range [...]*vec2.T{p0, p1, p2, p3, p} {
		if math.IsNaN(float64(v[0])) || math.IsNaN(float64(v[1])) ||
			math.IsInf(float64(v[0]), 0) || math.IsInf(float64(v[1]), 0) {
			return 0, vec2.T{}, 0, ErrNonFinite
		}
	}
	if tol <= 0 || math.IsNaN(float64(tol)) || math.IsInf(float64(tol), 0) {
		tol = defaultClosestPointTolerance
	}

	// Compute in float64: float32 input values can never overflow it,
	// and the result matches the float64 bezier2 package.
	// Coefficients of B(t) - p as a*t^3 + b*t^2 + c*t + d per component.
	ax := -float64(p0[0]) + 3*float64(p1[0]) - 3*float64(p2[0]) + float64(p3[0])
	ay := -float64(p0[1]) + 3*float64(p1[1]) - 3*float64(p2[1]) + float64(p3[1])
	bx := 3*float64(p0[0]) - 6*float64(p1[0]) + 3*float64(p2[0])
	by := 3*float64(p0[1]) - 6*float64(p1[1]) + 3*float64(p2[1])
	cx := -3*float64(p0[0]) + 3*float64(p1[0])
	cy := -3*float64(p0[1]) + 3*float64(p1[1])
	dx := float64(p0[0]) - float64(p[0])
	dy := float64(p0[1]) - float64(p[1])

	scale := 0.0
	for _, c := range [...]float64{ax, ay, bx, by, cx, cy, dx, dy} {
		scale = math.Max(scale, math.Abs(c))
	}
	if scale == 0 {
		// The curve is a single point located exactly at p.
		return 0, *p0, 0, nil
	}
	if ax == 0 && ay == 0 && bx == 0 && by == 0 && cx == 0 && cy == 0 {
		// Degenerate curve: all control points coincide.
		return 0, *p0, float32(math.Hypot(dx, dy)), nil
	}

	// Scale the problem to unit size so the root finder works for
	// arbitrarily small or large coordinates. Scaling f by a positive
	// constant does not change its roots.
	invScale := 1 / scale
	sax, say := ax*invScale, ay*invScale
	sbx, sby := bx*invScale, by*invScale
	scx, scy := cx*invScale, cy*invScale
	sdx, sdy := dx*invScale, dy*invScale

	// The squared distance to p is stationary where
	// f(t) = (B(t) - p) . B'(t) = 0, a polynomial of degree 5.
	f := [6]float64{
		scx*sdx + scy*sdy,
		2*(sbx*sdx+sby*sdy) + scx*scx + scy*scy,
		3*(sax*sdx+say*sdy) + 3*(sbx*scx+sby*scy),
		4*(sax*scx+say*scy) + 2*(sbx*sbx+sby*sby),
		5 * (sax*sbx + say*sby),
		3 * (sax*sax + say*say),
	}

	distAt := func(t float64) float64 {
		x := ((ax*t+bx)*t+cx)*t + dx
		y := ((ay*t+by)*t+cy)*t + dy
		return math.Hypot(x, y)
	}

	// Candidates: both end points and all interior stationary points,
	// in increasing t order so ties resolve to the smallest t.
	t64 := 0.0
	bestD := distAt(0)
	for _, r := range stationaryPoints(&f, float64(tol)) {
		if d := distAt(r); d < bestD {
			t64, bestD = r, d
		}
	}
	if d := distAt(1); d < bestD {
		t64, bestD = 1, d
	}

	bestT = float32(t64)
	bestPoint = vec2.T{
		float32(((ax*t64+bx)*t64+cx)*t64 + dx + float64(p[0])),
		float32(((ay*t64+by)*t64+cy)*t64 + dy + float64(p[1])),
	}
	return bestT, bestPoint, float32(bestD), nil
}

// stationaryPoints returns all roots of the degree <= 5 polynomial
// f (power basis, f[0] + f[1]*t + ... + f[5]*t^5) inside (0, 1),
// sorted in ascending order.
func stationaryPoints(f *[6]float64, tol float64) []float64 {
	// Convert to the Bernstein basis on [0, 1] to use the convex hull
	// property for root isolation.
	b := [6]float64{
		f[0],
		f[0] + f[1]/5,
		f[0] + 2*f[1]/5 + f[2]/10,
		f[0] + 3*f[1]/5 + 3*f[2]/10 + f[3]/10,
		f[0] + 4*f[1]/5 + 3*f[2]/5 + 2*f[3]/5 + f[4]/5,
		f[0] + f[1] + f[2] + f[3] + f[4] + f[5],
	}
	var roots []float64
	findRoots(&b, 0, 1, 0, tol, &roots)
	if len(roots) == 0 {
		return nil
	}
	sort.Float64s(roots)
	// Merge duplicates (a root exactly on a split point is found twice).
	merged := roots[:1]
	for _, r := range roots[1:] {
		if r-merged[len(merged)-1] > tol {
			merged = append(merged, r)
		}
	}
	return merged
}

// maxRootDepth bounds the recursion of findRoots. 64 halvings of [0, 1]
// are far below any useful parameter precision.
const maxRootDepth = 64

// findRoots isolates roots of a degree 5 polynomial in Bernstein form
// on [t0, t1] by recursive subdivision.
func findRoots(b *[6]float64, t0, t1 float64, depth int, tol float64, roots *[]float64) {
	pos, neg, zero := false, false, false
	for _, v := range b {
		switch {
		case v > 0:
			pos = true
		case v < 0:
			neg = true
		default:
			zero = true
		}
	}
	switch {
	case !pos && !neg:
		// Zero polynomial on this interval, no isolated root to report.
		return
	case pos != neg && !zero:
		// Strictly positive or strictly negative hull: no root inside.
		return
	case t1-t0 <= tol || depth >= maxRootDepth:
		*roots = append(*roots, 0.5*(t0+t1))
		return
	}
	// Subdivide at the midpoint with de Casteljau.
	var l1, l2, l3, l4, l5 [6]float64
	for i := 0; i < 5; i++ {
		l1[i] = 0.5 * (b[i] + b[i+1])
	}
	for i := 0; i < 4; i++ {
		l2[i] = 0.5 * (l1[i] + l1[i+1])
	}
	for i := 0; i < 3; i++ {
		l3[i] = 0.5 * (l2[i] + l2[i+1])
	}
	for i := 0; i < 2; i++ {
		l4[i] = 0.5 * (l3[i] + l3[i+1])
	}
	l5[0] = 0.5 * (l4[0] + l4[1])
	left := [6]float64{b[0], l1[0], l2[0], l3[0], l4[0], l5[0]}
	right := [6]float64{l5[0], l4[1], l3[2], l2[3], l1[4], b[5]}
	tm := 0.5 * (t0 + t1)
	findRoots(&left, t0, tm, depth+1, tol, roots)
	findRoots(&right, tm, t1, depth+1, tol, roots)
}
