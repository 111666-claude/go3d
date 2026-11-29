package vec3

import (
	stdmath "math"

	math "github.com/ungerik/go3d/fmath"
)

// HitRegion identifies the part of a capsule surface that a ray hit.
type HitRegion uint8

const (
	// HitRegionNone means no surface was hit.
	HitRegionNone HitRegion = iota
	// HitRegionShaft means the cylindrical middle part of a capsule was hit.
	HitRegionShaft
	// HitRegionCapA means the hemisphere around axis endpoint A was hit.
	HitRegionCapA
	// HitRegionCapB means the hemisphere around axis endpoint B was hit.
	HitRegionCapB
)

// seamEps relaxes the classification at the seam between the cylindrical
// shaft and the hemispherical end caps so rounding can not open a gap there.
const seamEps = 1e-6

// Capsule is a finite capsule, also called a capped cylinder or line segment
// swept by a sphere: every point whose distance to the axis segment AB is at
// most Radius. It is the exact shape of a character capsule collider, unlike
// an axis-aligned bounding box which would report hits in the rounded corners.
type Capsule struct {
	// A and B are the two endpoints of the capsule axis.
	A T
	B T
	// Radius is the radius of the cylindrical shaft and of the hemispherical end caps.
	Radius float32
}

// CapsuleHit is the result of a ray / capsule intersection query.
type CapsuleHit struct {
	// T is the non-negative ray parameter of the nearest intersection:
	// Point == Origin + T*Direction. It equals the hit distance when the ray
	// direction is unit length.
	T float32
	// Point is the intersection point on the capsule surface.
	Point T
	// Normal is the outward-pointing unit surface normal at Point.
	Normal T
	// Region tells whether the shaft or one of the hemispherical end caps was hit.
	Region HitRegion
}

// IntersectRay returns the nearest non-negative intersection of the ray
// Origin + t*Direction with the capsule and true, or a zero CapsuleHit and
// false if the ray does not hit the surface.
//
// The ray direction does not need to be normalized: T is then a parameter
// rather than a distance. Rays starting inside the capsule report the exit
// point with its outward normal. Tangent rays report the touching point.
// A zero-length capsule axis is treated as a sphere. A zero or non-finite
// radius, a zero/non-finite ray direction or any non-finite ray or axis
// coordinate results in no hit.
func (capsule *Capsule) IntersectRay(origin, direction *T) (CapsuleHit, bool) {
	if capsule.Radius <= 0 || !isFinite32(capsule.Radius) ||
		!finiteVec(origin) || !finiteVec(direction) ||
		!finiteVec(&capsule.A) || !finiteVec(&capsule.B) {
		return CapsuleHit{}, false
	}

	dirLenSqr := direction.LengthSqr()
	if dirLenSqr == 0 || !isFinite32(dirLenSqr) {
		return CapsuleHit{}, false
	}

	axis := capsule.B.Subed(&capsule.A)
	axisLenSqr := axis.LengthSqr()

	var (
		bestT       float32 = float32(stdmath.Inf(1))
		bestRegion          = HitRegionNone
		bestCenter  T
		bestIsShaft bool
	)

	// Cylindrical shaft. It only exists when the axis has non-zero length.
	if axisLenSqr > 0 && isFinite32(axisLenSqr) {
		// Relative position of the ray origin and its perpendicular
		// component relative to the capsule axis.
		rel := origin.Subed(&capsule.A)
		relOnAxis := Dot(&rel, &axis)
		dirOnAxis := Dot(direction, &axis)

		perp := T{
			rel[0] - axis[0]*relOnAxis/axisLenSqr,
			rel[1] - axis[1]*relOnAxis/axisLenSqr,
			rel[2] - axis[2]*relOnAxis/axisLenSqr,
		}
		perpDir := T{
			direction[0] - axis[0]*dirOnAxis/axisLenSqr,
			direction[1] - axis[1]*dirOnAxis/axisLenSqr,
			direction[2] - axis[2]*dirOnAxis/axisLenSqr,
		}

		a := Dot(&perpDir, &perpDir)
		b := 2 * Dot(&perpDir, &perp)
		c := Dot(&perp, &perp) - capsule.Radius*capsule.Radius

		if a > 0 {
			if t1, t2, ok := solveQuadratic(a, b, c); ok {
				eps := seamEps * (1 + math.Abs(b)/a)
				for _, t := range [2]float32{t1, t2} {
					if t < -eps || t >= bestT {
						continue
					}
					// Point on the infinite axis line closest to the hit point.
					s := (relOnAxis + t*dirOnAxis) / axisLenSqr
					if s >= -seamEps && s <= 1+seamEps {
						if t <= 0 {
							t = 0
						}
						bestT = t
						bestRegion = HitRegionShaft
						bestIsShaft = true
					}
				}
			}
		}
		// A ray parallel to the axis (a == 0) either stays outside the
		// cylinder radius or runs inside it. A ray strictly inside exits
		// through an end cap, which is handled below. A ray starting on the
		// shaft surface is tangent and touches at t == 0.
		if a == 0 && c <= seamEps*capsule.Radius*capsule.Radius &&
			c >= -seamEps*capsule.Radius*capsule.Radius {
			s0 := relOnAxis / axisLenSqr
			if s0 >= -seamEps && s0 <= 1+seamEps {
				bestT = 0
				bestRegion = HitRegionShaft
				bestIsShaft = true
			}
		}
	}

	// Hemispherical end caps: the outward halves of the two endpoint spheres.
	// For a zero-length axis both endpoints coincide and the capsule is a
	// sphere, so testing one cap is enough and both cap regions are equivalent.
	caps := [2]struct {
		center T
		region HitRegion
		skip   bool
	}{
		{capsule.A, HitRegionCapA, false},
		{capsule.B, HitRegionCapB, axisLenSqr == 0},
	}
	for _, cap := range caps {
		if cap.skip {
			continue
		}
		rel := origin.Subed(&cap.center)
		a := dirLenSqr
		b := 2 * Dot(direction, &rel)
		c := Dot(&rel, &rel) - capsule.Radius*capsule.Radius

		t1, t2, ok := solveQuadratic(a, b, c)
		if !ok {
			continue
		}
		eps := seamEps * (1 + math.Abs(b)/a)
		for _, t := range [2]float32{t1, t2} {
			if t < -eps || t > bestT {
				continue
			}
			point := T{
				origin[0] + t*direction[0],
				origin[1] + t*direction[1],
				origin[2] + t*direction[2],
			}
			// Position of the hit projected onto the axis, measured from A.
			var s float32
			if axisLenSqr > 0 {
				toPoint := point.Subed(&capsule.A)
				s = Dot(&toPoint, &axis) / axisLenSqr
			}
			// The cap hemisphere faces away from the shaft: cap A for s <= 0,
			// cap B for s >= 1. The seam tolerance avoids a gap at the equator.
			if (cap.region == HitRegionCapA && s <= seamEps) ||
				(cap.region == HitRegionCapB && s >= 1-seamEps) {
				if t <= 0 {
					t = 0
				}
				bestT = t
				bestRegion = cap.region
				bestIsShaft = false
				bestCenter = cap.center
			}
		}
	}

	if bestRegion == HitRegionNone {
		return CapsuleHit{}, false
	}

	hit := CapsuleHit{T: bestT, Region: bestRegion}
	hit.Point = T{
		origin[0] + bestT*direction[0],
		origin[1] + bestT*direction[1],
		origin[2] + bestT*direction[2],
	}

	if bestIsShaft {
		// Outward normal of the shaft: perpendicular component of the vector
		// from the axis to the hit point.
		toPoint := hit.Point.Subed(&capsule.A)
		onAxis := Dot(&toPoint, &axis) / axisLenSqr
		hit.Normal = T{
			toPoint[0] - axis[0]*onAxis,
			toPoint[1] - axis[1]*onAxis,
			toPoint[2] - axis[2]*onAxis,
		}
		if nLenSqr := hit.Normal.LengthSqr(); nLenSqr > 0 {
			hit.Normal.Scale(1 / math.Sqrt(nLenSqr))
		} else {
			// Numerically degenerate point on the axis: fall back to a vector
			// perpendicular to the axis.
			hit.Normal = axis.Normal()
		}
	} else {
		// Outward normal of an end cap: away from the sphere center.
		hit.Normal = hit.Point.Subed(&bestCenter)
		if nLenSqr := hit.Normal.LengthSqr(); nLenSqr > 0 {
			hit.Normal.Scale(1 / math.Sqrt(nLenSqr))
		} else {
			// Hit point coincides with the center (origin at the endpoint):
			// use the axis direction as outward normal.
			if axisLenSqr > 0 {
				if bestRegion == HitRegionCapB {
					hit.Normal = axis.Scaled(1 / math.Sqrt(axisLenSqr))
				} else {
					hit.Normal = axis.Scaled(-1 / math.Sqrt(axisLenSqr))
				}
			} else {
				hit.Normal = UnitX
			}
		}
	}

	return hit, true
}

// solveQuadratic solves a*t^2 + b*t + c == 0 with a > 0. It returns the two
// real roots in unordered order and true when the discriminant is non-negative,
// otherwise false. The numerically stable q-formulation is used so that a ray
// starting on the surface keeps its zero root.
func solveQuadratic(a, b, c float32) (t1, t2 float32, ok bool) {
	disc := b*b - 4*a*c
	if disc < 0 || !isFinite32(disc) {
		return 0, 0, false
	}
	sqrtDisc := math.Sqrt(disc)
	var q float32
	if b < 0 {
		q = -0.5 * (b - sqrtDisc)
	} else {
		q = -0.5 * (b + sqrtDisc)
	}
	if q == 0 {
		return 0, 0, true
	}
	return q / a, c / q, true
}

func finiteVec(v *T) bool {
	return isFinite32(v[0]) && isFinite32(v[1]) && isFinite32(v[2])
}

func isFinite32(v float32) bool {
	return !stdmath.IsNaN(float64(v)) && !stdmath.IsInf(float64(v), 0)
}
