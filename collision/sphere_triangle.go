// Package collision provides continuous (swept) collision queries,
// e.g. the earliest time of contact between a moving sphere and a
// static triangle within one frame.
package collision

import (
	math "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
)

// epsilon is used for degenerate/parallel geometry checks.
const epsilon = 1e-6

// insideTolerance is the barycentric tolerance for the point-in-triangle test.
const insideTolerance = 1e-4

// SweepSphereTriangle computes the earliest time of contact between a sphere
// of the given radius, whose center moves from center by displacement during
// the current frame, and the static triangle (a, b, c). It catches contacts
// with the triangle face, its edges and its vertices, so even a fast sphere
// that crosses a thin triangle within a single frame is detected.
//
// The returned time t is normalized to the frame interval [0, 1], so the
// sphere center at the moment of contact is center + displacement*t.
// point is the contact point on the triangle and normal is the contact
// normal pointing from the triangle towards the sphere.
//
// Deterministic special cases:
//   - If the sphere already overlaps (or exactly touches) the triangle at
//     the start of the frame, t is 0 and point/normal describe the closest
//     triangle feature.
//   - If the sphere moves away from the triangle, hit is false.
//   - A zero displacement only reports a hit for an initial overlap.
//   - A degenerate (zero area) triangle is tested as its edges/vertices only.
//   - A path exactly tangent (grazing) to the triangle counts as a hit.
//
// If there is no contact within the frame, hit is false and the other
// return values are zero.
func SweepSphereTriangle(center, displacement *vec3.T, radius float32, a, b, c *vec3.T) (hit bool, t float32, point vec3.T, normal vec3.T) {
	// Initial overlap (this also settles the zero displacement case).
	closest := ClosestPointOnTriangle(center, a, b, c)
	toCenter := vec3.Sub(center, &closest)
	if toCenter.LengthSqr() <= radius*radius {
		return true, 0, closest, initialContactNormal(center, &closest, a, b, c)
	}
	if displacement.IsZero() {
		return false, 0, vec3.Zero, vec3.Zero
	}

	best := float32(2) // sentinel, any valid t is in [0, 1]

	// Face test: sweep against the triangle plane, then check whether the
	// contact point on the plane lies inside the triangle.
	edge1 := vec3.Sub(b, a)
	edge2 := vec3.Sub(c, a)
	n := vec3.Cross(&edge1, &edge2)
	if n.LengthSqr() > epsilon*epsilon {
		n.Normalize()
		d0 := vec3.Dot(&n, center) - vec3.Dot(&n, a) // signed plane distance at t=0
		vn := vec3.Dot(&n, displacement)
		if math.Abs(vn) > epsilon {
			t0 := (radius - d0) / vn
			t1 := (-radius - d0) / vn
			if t0 > t1 {
				t0, t1 = t1, t0
			}
			if t0 >= 0 && t0 <= 1 && t0 < best {
				side := float32(1)
				if d0 < 0 {
					side = -1
				}
				offset := n.Scaled(-radius * side)
				move := displacement.Scaled(t0)
				centerAt := center.Added(&move)
				p := centerAt.Added(&offset)
				if pointInTriangle(&p, a, b, c) {
					best = t0
					point = p
					normal = n.Scaled(side)
				}
			}
		}
	}

	// Edge tests: sweep against each edge segment (interior only, the end
	// points are covered by the vertex tests below).
	edges := [3][2]vec3.T{{*a, *b}, {*b, *c}, {*c, *a}}
	for i := range edges {
		if tt, p, ok := sweepSphereSegment(center, displacement, radius, &edges[i][0], &edges[i][1]); ok && tt < best {
			best = tt
			point = p
			move := displacement.Scaled(tt)
			centerAt := center.Added(&move)
			n := vec3.Sub(&centerAt, &p)
			normal = n.Normalized()
		}
	}

	// Vertex tests.
	vertices := [3]vec3.T{*a, *b, *c}
	for i := range vertices {
		if tt, ok := sweepSpherePoint(center, displacement, radius, &vertices[i]); ok && tt < best {
			best = tt
			point = vertices[i]
			move := displacement.Scaled(tt)
			centerAt := center.Added(&move)
			n := vec3.Sub(&centerAt, &point)
			normal = n.Normalized()
		}
	}

	if best <= 1 {
		return true, best, point, normal
	}
	return false, 0, vec3.Zero, vec3.Zero
}

// initialContactNormal returns the contact normal for an initial overlap:
// from the closest triangle point towards the sphere center. If the center
// lies exactly on the triangle, the face normal is used; for a fully
// degenerate triangle UnitZ is returned as a deterministic fallback.
func initialContactNormal(center, closest *vec3.T, a, b, c *vec3.T) vec3.T {
	d := vec3.Sub(center, closest)
	if !d.IsZero() {
		return d.Normalized()
	}
	edge1 := vec3.Sub(b, a)
	edge2 := vec3.Sub(c, a)
	n := vec3.Cross(&edge1, &edge2)
	if !n.IsZero() {
		return n.Normalized()
	}
	return vec3.UnitZ
}

// sweepSpherePoint returns the earliest t in [0, 1] at which the swept sphere
// touches the static point p.
func sweepSpherePoint(center, displacement *vec3.T, radius float32, p *vec3.T) (t float32, ok bool) {
	w := vec3.Sub(center, p)
	v := *displacement
	A := v.LengthSqr()
	if A < epsilon*epsilon {
		return 0, false
	}
	B := 2 * vec3.Dot(&w, &v)
	C := w.LengthSqr() - radius*radius
	disc := B*B - 4*A*C
	if disc < 0 {
		return 0, false
	}
	t = (-B - math.Sqrt(disc)) / (2 * A)
	if t < 0 || t > 1 {
		return 0, false
	}
	return t, true
}

// sweepSphereSegment returns the earliest t in [0, 1] at which the swept
// sphere touches the interior of the segment p0-p1, together with the
// contact point on the segment.
func sweepSphereSegment(center, displacement *vec3.T, radius float32, p0, p1 *vec3.T) (t float32, point vec3.T, ok bool) {
	u := vec3.Sub(p1, p0)
	uu := u.LengthSqr()
	if uu < epsilon*epsilon {
		// Zero length segment, treat as a point.
		t, ok = sweepSpherePoint(center, displacement, radius, p0)
		return t, *p0, ok
	}
	w := vec3.Sub(center, p0)
	v := *displacement
	vv := v.LengthSqr()
	vu := vec3.Dot(&v, &u)
	wv := vec3.Dot(&w, &v)
	wu := vec3.Dot(&w, &u)
	ww := w.LengthSqr()

	// Quadratic for the infinite cylinder around the segment line.
	A := uu*vv - vu*vu
	if math.Abs(A) < epsilon*epsilon {
		// Motion parallel to the segment: either no contact or an initial
		// overlap (handled by the caller), the end points are covered by
		// the vertex tests.
		return 0, vec3.Zero, false
	}
	B := 2 * (uu*wv - wu*vu)
	C := uu*ww - wu*wu - radius*radius*uu
	disc := B*B - 4*A*C
	if disc < 0 {
		return 0, vec3.Zero, false
	}
	t = (-B - math.Sqrt(disc)) / (2 * A)
	if t < 0 || t > 1 {
		return 0, vec3.Zero, false
	}
	s := (wu + t*vu) / uu
	if s < 0 || s > 1 {
		// Contact lies beyond the segment ends, covered by the vertex tests.
		return 0, vec3.Zero, false
	}
	scaled := u.Scaled(s)
	return t, p0.Added(&scaled), true
}

// pointInTriangle checks whether p, assumed to lie on the triangle plane,
// is inside the triangle (a, b, c) using barycentric coordinates.
func pointInTriangle(p, a, b, c *vec3.T) bool {
	v0 := vec3.Sub(c, a)
	v1 := vec3.Sub(b, a)
	v2 := vec3.Sub(p, a)
	dot00 := vec3.Dot(&v0, &v0)
	dot01 := vec3.Dot(&v0, &v1)
	dot02 := vec3.Dot(&v0, &v2)
	dot11 := vec3.Dot(&v1, &v1)
	dot12 := vec3.Dot(&v1, &v2)
	denom := dot00*dot11 - dot01*dot01
	if math.Abs(denom) < epsilon*epsilon {
		return false
	}
	inv := 1 / denom
	u := (dot11*dot02 - dot01*dot12) * inv
	v := (dot00*dot12 - dot01*dot02) * inv
	return u >= -insideTolerance && v >= -insideTolerance && u+v <= 1+insideTolerance
}

// ClosestPointOnTriangle returns the point on the triangle (a, b, c) closest
// to p. Degenerate (zero area) triangles are reduced to their edges/vertices.
func ClosestPointOnTriangle(p, a, b, c *vec3.T) vec3.T {
	ab := vec3.Sub(b, a)
	ac := vec3.Sub(c, a)
	// Degenerate triangle: fall back to the closest point on the edges.
	n := vec3.Cross(&ab, &ac)
	if n.LengthSqr() <= epsilon*epsilon {
		best := closestPointOnSegment(p, a, b)
		bestDist := vec3.SquareDistance(p, &best)
		if q := closestPointOnSegment(p, b, c); vec3.SquareDistance(p, &q) < bestDist {
			best = q
			bestDist = vec3.SquareDistance(p, &q)
		}
		if q := closestPointOnSegment(p, c, a); vec3.SquareDistance(p, &q) < bestDist {
			best = q
		}
		return best
	}

	ap := vec3.Sub(p, a)
	d1 := vec3.Dot(&ab, &ap)
	d2 := vec3.Dot(&ac, &ap)
	if d1 <= 0 && d2 <= 0 {
		return *a
	}
	bp := vec3.Sub(p, b)
	d3 := vec3.Dot(&ab, &bp)
	d4 := vec3.Dot(&ac, &bp)
	if d3 >= 0 && d4 <= d3 {
		return *b
	}
	vc := d1*d4 - d3*d2
	if vc <= 0 && d1 >= 0 && d3 <= 0 {
		v := d1 / (d1 - d3)
		scaled := ab.Scaled(v)
		return a.Added(&scaled)
	}
	cp := vec3.Sub(p, c)
	d5 := vec3.Dot(&ab, &cp)
	d6 := vec3.Dot(&ac, &cp)
	if d6 >= 0 && d5 <= d6 {
		return *c
	}
	vb := d5*d2 - d1*d6
	if vb <= 0 && d2 >= 0 && d6 <= 0 {
		w := d2 / (d2 - d6)
		scaled := ac.Scaled(w)
		return a.Added(&scaled)
	}
	va := d3*d6 - d5*d4
	if va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0 {
		w := (d4 - d3) / ((d4 - d3) + (d5 - d6))
		bc := vec3.Sub(c, b)
		scaled := bc.Scaled(w)
		return b.Added(&scaled)
	}
	denom := 1 / (va + vb + vc)
	v := vb * denom
	w := vc * denom
	scaledAB := ab.Scaled(v)
	scaledAC := ac.Scaled(w)
	r := a.Added(&scaledAB)
	return r.Added(&scaledAC)
}

// closestPointOnSegment returns the point on the segment a-b closest to p.
func closestPointOnSegment(p, a, b *vec3.T) vec3.T {
	ab := vec3.Sub(b, a)
	denom := ab.LengthSqr()
	if denom <= epsilon*epsilon {
		return *a
	}
	ap := vec3.Sub(p, a)
	t := vec3.Dot(&ap, &ab) / denom
	if t < 0 {
		t = 0
	} else if t > 1 {
		t = 1
	}
	scaled := ab.Scaled(t)
	return a.Added(&scaled)
}
