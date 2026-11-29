// Package torus implements a numerically robust ray/torus intersection
// in float64 that is shared by the float32 and float64 vec3 packages,
// so both agree within float32 rounding tolerance.
package torus

import "math"

// Intersect computes the nearest non-negative intersection of a ray with a
// finite ring torus. The torus is defined by its center, its rotation axis
// (need not be normalized), the major radius R (torus center to tube center)
// and the minor radius r (tube radius). The ray direction need not be
// normalized; the returned distance is the geometric distance from the ray
// origin to the hit point.
//
// It returns the distance, the hit point and the outward pointing unit
// normal at the hit point. hit is false when the ray misses the torus
// (including rays passing through the center hole) and for degenerate
// input: zero or non-finite axis/direction, non-positive or non-finite
// radii, minor radius greater than major radius, or non-finite vectors.
//
// If the ray origin is inside the solid torus, the first exit point is
// returned. Tangential touches are reported as hits.
func Intersect(rayOrigin, rayDirection, center, axis [3]float64, majorRadius, minorRadius float64) (distance float64, point, normal [3]float64, hit bool) {
	if !finite3(rayOrigin) || !finite3(rayDirection) || !finite3(center) || !finite3(axis) ||
		!finite(majorRadius) || !finite(minorRadius) {
		return 0, [3]float64{}, [3]float64{}, false
	}
	if majorRadius <= 0 || minorRadius <= 0 || minorRadius > majorRadius {
		return 0, [3]float64{}, [3]float64{}, false
	}
	axisLen := length3(axis)
	if !(axisLen > 0) || math.IsInf(axisLen, 0) {
		return 0, [3]float64{}, [3]float64{}, false
	}

	// Orthonormal basis (u, v, w) with w along the torus axis.
	w := scale3(axis, 1/axisLen)
	var a [3]float64
	if math.Abs(w[2]) < 0.9 {
		a = [3]float64{0, 0, 1}
	} else {
		a = [3]float64{1, 0, 0}
	}
	u := cross3(w, a)
	u = scale3(u, 1/length3(u))
	v := cross3(w, u)

	// Ray in the torus local frame (torus at origin, axis = Z).
	oc := sub3(rayOrigin, center)
	o := [3]float64{dot3(oc, u), dot3(oc, v), dot3(oc, w)}
	d := [3]float64{dot3(rayDirection, u), dot3(rayDirection, v), dot3(rayDirection, w)}
	dl := length3(d)
	if !(dl > 0) || math.IsInf(dl, 0) {
		return 0, [3]float64{}, [3]float64{}, false
	}
	d = scale3(d, 1/dl)

	// Ray/torus intersection leads to a quartic in the ray parameter t:
	// t^4 + B t^3 + C t^2 + D t + E = 0 (with unit direction).
	R := majorRadius
	r := minorRadius
	m := dot3(o, o)
	n := dot3(o, d)
	k := m - r*r - R*R
	roots := solveQuartic(
		4*n,
		2*k+4*n*n+4*R*R*d[2]*d[2],
		4*n*k+8*R*R*o[2]*d[2],
		k*k-4*R*R*(r*r-o[2]*o[2]),
	)

	// Nearest non-negative root; tiny negative roots are snapped to zero
	// so a ray starting exactly on the surface reports distance 0.
	tol := 1e-9 * (1 + math.Sqrt(m))
	best := math.Inf(1)
	for _, t := range roots {
		if t < -tol {
			continue
		}
		if t < 0 {
			t = 0
		}
		if t < best {
			best = t
		}
	}
	if math.IsInf(best, 1) {
		return 0, [3]float64{}, [3]float64{}, false
	}

	// Hit point in the local frame.
	pl := add3(o, scale3(d, best))

	// Outward normal: direction from the nearest point on the tube
	// center circle to the hit point.
	var nl [3]float64
	if l := math.Hypot(pl[0], pl[1]); l > 1e-9*R {
		f := R / l
		nl = [3]float64{pl[0] - f*pl[0], pl[1] - f*pl[1], pl[2]}
	} else {
		// Hit point on the torus axis (only possible for a horn torus,
		// R == r, at the inner pinch point).
		nl = [3]float64{0, 0, 1}
		if pl[2] < 0 {
			nl[2] = -1
		}
	}
	nl = scale3(nl, 1/length3(nl))

	// Back to the world frame.
	normal = add3(add3(scale3(u, nl[0]), scale3(v, nl[1])), scale3(w, nl[2]))
	point = add3(center, add3(add3(scale3(u, pl[0]), scale3(v, pl[1])), scale3(w, pl[2])))
	return best, point, normal, true
}

// solveQuartic returns the real roots of x^4 + b x^3 + c x^2 + d x + e = 0
// using Ferrari's method with a resolvent cubic.
func solveQuartic(b, c, d, e float64) []float64 {
	// Depressed quartic with x = y - b/4: y^4 + p y^2 + q y + r = 0.
	p := c - 3*b*b/8
	q := d - b*c/2 + b*b*b/8
	r := e - b*d/4 + b*b*c/16 - 3*b*b*b*b/256

	var roots []float64
	if math.Abs(q) <= 1e-12*(1+math.Abs(p)+math.Abs(r)) {
		// Biquadratic: z^2 + p z + r = 0 with z = y^2.
		disc := p*p - 4*r
		if disc >= -1e-12*(p*p+4*math.Abs(r)+1) {
			if disc < 0 {
				disc = 0
			}
			sq := math.Sqrt(disc)
			for _, z := range [2]float64{(-p + sq) / 2, (-p - sq) / 2} {
				if z >= -1e-12*(1+math.Abs(p)) {
					if z < 0 {
						z = 0
					}
					y := math.Sqrt(z)
					roots = append(roots, y, -y)
				}
			}
		}
	} else {
		// Factor into (y^2 + s y + t1)(y^2 - s y + t2) with s = sqrt(2m),
		// where m is a positive root of the resolvent cubic.
		m := resolventCubic(p, q, r)
		if m < 0 {
			m = 0
		}
		s := math.Sqrt(2 * m)
		if !(s > 0) {
			// Numerically degenerate; q != 0 implies m > 0 analytically.
			return nil
		}
		t1 := m + p/2 - q/(2*s)
		t2 := m + p/2 + q/(2*s)
		roots = append(roots, solveQuadratic(s, t1)...)
		roots = append(roots, solveQuadratic(-s, t2)...)
	}

	shift := b / 4
	for i := range roots {
		roots[i] -= shift
	}
	return roots
}

// solveQuadratic returns the real roots of x^2 + b x + c = 0. Small negative
// discriminants are treated as zero so tangential (double) roots survive.
func solveQuadratic(b, c float64) []float64 {
	disc := b*b - 4*c
	if disc < -1e-12*(b*b+4*math.Abs(c)+1) {
		return nil
	}
	if disc < 0 {
		disc = 0
	}
	sq := math.Sqrt(disc)
	// Numerically stable root computation.
	q := -(b + math.Copysign(sq, b)) / 2
	if q == 0 {
		return []float64{0}
	}
	return []float64{q, c / q}
}

// resolventCubic returns the largest real root of
// m^3 + p m^2 + (p^2/4 - r) m - q^2/8 = 0 (q != 0), which is positive.
func resolventCubic(p, q, r float64) float64 {
	a := p
	b := p*p/4 - r
	c := -q * q / 8

	// Depressed cubic with m = z - a/3: z^3 + pp z + qq = 0.
	pp := b - a*a/3
	qq := 2*a*a*a/27 - a*b/3 + c

	disc := qq*qq/4 + pp*pp*pp/27
	if disc > 0 {
		sq := math.Sqrt(disc)
		z := math.Cbrt(-qq/2+sq) + math.Cbrt(-qq/2-sq)
		return z - a/3
	}
	if pp < 0 {
		// Three real roots, trigonometric solution; k = 0 is the largest.
		ri := 2 * math.Sqrt(-pp/3)
		arg := 3 * qq / (2 * pp) * math.Sqrt(-3/pp)
		theta := math.Acos(math.Min(1, math.Max(-1, arg))) / 3
		return ri*math.Cos(theta) - a/3
	}
	return -a / 3
}

func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

func finite3(v [3]float64) bool {
	return finite(v[0]) && finite(v[1]) && finite(v[2])
}

func dot3(a, b [3]float64) float64 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

func cross3(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func add3(a, b [3]float64) [3]float64 {
	return [3]float64{a[0] + b[0], a[1] + b[1], a[2] + b[2]}
}

func sub3(a, b [3]float64) [3]float64 {
	return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]}
}

func scale3(a [3]float64, f float64) [3]float64 {
	return [3]float64{a[0] * f, a[1] * f, a[2] * f}
}

func length3(a [3]float64) float64 {
	return math.Sqrt(dot3(a, a))
}
