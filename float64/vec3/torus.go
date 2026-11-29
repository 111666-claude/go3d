package vec3

import (
	"github.com/ungerik/go3d/internal/torus"
)

// Torus is a finite ring torus defined by its Center, its rotation Axis
// (need not be normalized), the MajorRadius (torus center to tube center)
// and the MinorRadius (tube radius).
type Torus struct {
	Center      T
	Axis        T
	MajorRadius float64
	MinorRadius float64
}

// RayIntersection returns the nearest non-negative intersection of the ray
// (rayOrigin + t*rayDirection, t >= 0) with the torus surface. The ray
// direction need not be normalized; the returned distance is the geometric
// distance from the ray origin to the hit point, and point and normal are
// the hit point and the outward pointing unit normal there.
//
// hit is false when the ray misses the torus (including rays passing
// through the center hole) and for degenerate input: zero or non-finite
// axis/direction, non-positive or non-finite radii, or a minor radius
// greater than the major radius. If the ray origin is inside the solid
// torus, the first exit point is returned. Tangential touches are
// reported as hits.
func (torus_ *Torus) RayIntersection(rayOrigin, rayDirection *T) (distance float64, point, normal T, hit bool) {
	dist, p, n, ok := torus.Intersect(
		[3]float64(*rayOrigin),
		[3]float64(*rayDirection),
		[3]float64(torus_.Center),
		[3]float64(torus_.Axis),
		torus_.MajorRadius,
		torus_.MinorRadius,
	)
	if !ok {
		return 0, T{}, T{}, false
	}
	return dist, T(p), T(n), true
}
