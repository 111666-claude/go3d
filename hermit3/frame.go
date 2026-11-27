package hermit

import (
	"errors"
	"math"

	mathf "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
)

// epsilon factors are relative to the magnitude of the input data,
// so the same logic works for both float32 and float64 precision.
const (
	// epsScale is the relative length under which a tangent or a point
	// displacement is treated as (near) zero.
	epsScale = 1e-7
	// epsOrtho is the squared-length threshold below which a projected
	// normal is considered degenerate and rebuilt from a fallback axis.
	epsOrtho = 1e-12
)

// Frame is an orthonormal, right handed orientation at a point of a curve.
// Tangent is the unit direction of travel, Normal is the transported "up"
// direction and Binormal completes the right handed system:
//
//	Tangent × Normal = Binormal
//
// Unlike a Frenet frame, frames produced by Frames() are transported with
// minimal twist and do not flip on straight segments or at inflection points.
type Frame struct {
	Point    vec3.T
	Tangent  vec3.T
	Normal   vec3.T
	Binormal vec3.T
}

var (
	errNoParams         = errors.New("hermit3.Frames: params must contain at least one parameter")
	errParamsNotOrdered = errors.New("hermit3.Frames: params must be finite and strictly increasing")
	errNonFiniteVector  = errors.New("hermit3.Frames: all control points, tangents and the up vector must be finite")
)

// isFinite reports whether v contains neither NaN nor Inf values.
func isFinite(v *vec3.T) bool {
	for i := 0; i < 3; i++ {
		x := float64(v[i])
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return false
		}
	}
	return true
}

func maxF(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

func clampF(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// fallbackAxis returns a deterministic unit coordinate axis that is least
// aligned with tangent, so it is never parallel to it.
func fallbackAxis(tangent *vec3.T) vec3.T {
	ax := mathf.Abs(tangent[0])
	ay := mathf.Abs(tangent[1])
	az := mathf.Abs(tangent[2])
	switch {
	case ax <= ay && ax <= az:
		return vec3.UnitX
	case ay <= az:
		return vec3.UnitY
	default:
		return vec3.UnitZ
	}
}

// projectOut removes the component of v parallel to unit tangent and
// normalizes the remainder. A degenerate remainder gets a deterministic
// fallback axis before projection.
func projectOut(v, tangent *vec3.T) vec3.T {
	d := vec3.Dot(v, tangent)
	proj := tangent.Scaled(d)
	n := v.Subed(&proj)
	if n.LengthSqr() < epsOrtho {
		axis := fallbackAxis(tangent)
		d = vec3.Dot(&axis, tangent)
		proj = tangent.Scaled(d)
		n = axis.Subed(&proj)
	}
	n.Normalize()
	return n
}

// buildFrame orthonormalizes up against tangent and returns a right handed
// frame. A degenerate up vector (zero or parallel to tangent) gets a
// deterministic fallback axis.
func buildFrame(point, tangent, up *vec3.T) Frame {
	t := *tangent
	n := projectOut(up, &t)
	b := vec3.Cross(&t, &n)
	return Frame{Point: *point, Tangent: t, Normal: n, Binormal: b}
}

// reflect reflects v across the plane with the given unit normal.
func reflect(v, normal *vec3.T) vec3.T {
	f := 2 * vec3.Dot(v, normal)
	scaled := normal.Scaled(f)
	return v.Subed(&scaled)
}

// rodrigues rotates the unit vector v around unit axis k by the angle
// whose cosine and sine are given, then re-normalizes.
func rodrigues(v, k *vec3.T, cosAngle, sinAngle float32) vec3.T {
	cross := vec3.Cross(k, v)
	result := v.Scaled(cosAngle)
	sinPart := cross.Scaled(sinAngle)
	result.Add(&sinPart)
	dotPart := k.Scaled(vec3.Dot(k, v) * (1 - cosAngle))
	result.Add(&dotPart)
	return result.Normalized()
}

// transport carries the previous frame to a new tangent, minimizing twist.
// It uses Klok's double reflection method (two Householder reflections),
// which is a rotation minimizing frame. Degenerate steps (no movement,
// no tangent change or a 180 degree tangent reversal) fall back to a
// rotation in the common normal plane, or keep the previous frame.
func transport(prev *Frame, point, tangent *vec3.T, pointEps, tangentEps float32) Frame {
	t := *tangent
	d := point.Subed(&prev.Point)

	// Identical or nearly identical sample, or unchanged tangent:
	// keep the orientation, re-projected onto the (possibly new) tangent.
	if d.LengthSqr() <= pointEps*pointEps || prev.Tangent.PracticallyEquals(&t, tangentEps) {
		n := projectOut(&prev.Normal, &t)
		b := vec3.Cross(&t, &n)
		return Frame{Point: *point, Tangent: t, Normal: n, Binormal: b}
	}

	// Reflection 1: plane through the previous point, normal on the chord.
	dNorm := d.Normalized()
	r1T := reflect(&prev.Tangent, &dNorm)
	r1N := reflect(&prev.Normal, &dNorm)

	// A 180 degree tangent reversal makes the second reflection undefined
	// (the chord is parallel to the reversed tangent). Rotate the old frame
	// around the shared rotation axis instead.
	if r1T.LengthSqr() < epsOrtho {
		axis := vec3.Cross(&prev.Tangent, &t)
		if axis.LengthSqr() < epsOrtho {
			n := projectOut(&prev.Normal, &t)
			b := vec3.Cross(&t, &n)
			return Frame{Point: *point, Tangent: t, Normal: n, Binormal: b}
		}
		axis.Normalize()
		cosA := clampF(vec3.Dot(&prev.Tangent, &t), -1, 1)
		sinA := mathf.Sqrt(1 - cosA*cosA)
		n := rodrigues(&prev.Normal, &axis, cosA, sinA)
		n = projectOut(&n, &t)
		b := vec3.Cross(&t, &n)
		return Frame{Point: *point, Tangent: t, Normal: n, Binormal: b}
	}

	r1T.Normalize()

	// Reflection 2: plane through the new point, normal on the bisector
	// of the reflected old tangent and the new tangent.
	bisector := t.Subed(&r1T)
	if bisector.LengthSqr() < epsOrtho {
		// Tangent kept its direction: carry the frame over unchanged.
		n := projectOut(&prev.Normal, &t)
		b := vec3.Cross(&t, &n)
		return Frame{Point: *point, Tangent: t, Normal: n, Binormal: b}
	}
	bisector.Normalize()
	n := reflect(&r1N, &bisector)
	n = projectOut(&n, &t)
	b := vec3.Cross(&t, &n)
	return Frame{Point: *point, Tangent: t, Normal: n, Binormal: b}
}

// Frames samples a rotation minimizing frame along a Hermite spline.
//
// pointA/tangentA and pointB/tangentB define the cubic Hermite segment,
// up is the desired "up" direction at the first sample and params is an
// ordered, strictly increasing list of curve parameters (typically in
// the range 0..1). For every parameter the position, unit tangent, normal
// and binormal of a continuous, orthonormal and right handed frame are
// returned. The frame is transported from sample to sample with minimal
// twist, so straight segments and inflection points never cause a flip
// as a Frenet frame would.
//
// Degenerate input is handled deterministically:
//   - non-finite control data, up vector or parameters, and parameters
//     that are empty or not strictly increasing result in an error;
//   - (near) zero tangents are replaced by the tangent of the nearest
//     valid sample, or by the secant between neighboring points;
//   - when the up vector is zero or parallel to the first tangent, a
//     deterministic fallback axis (the coordinate axis least aligned
//     with the tangent) is used;
//   - extremely close neighboring parameters reuse the previous
//     orientation, re-projected onto the new tangent.
func Frames(pointA, tangentA, pointB, tangentB *vec3.T, up *vec3.T, params []float32) ([]Frame, error) {
	if len(params) == 0 {
		return nil, errNoParams
	}
	if !isFinite(pointA) || !isFinite(tangentA) || !isFinite(pointB) || !isFinite(tangentB) || !isFinite(up) {
		return nil, errNonFiniteVector
	}
	for i, p := range params {
		x := float64(p)
		if math.IsNaN(x) || math.IsInf(x, 0) || (i > 0 && p <= params[i-1]) {
			return nil, errParamsNotOrdered
		}
	}

	n := len(params)
	points := make([]vec3.T, n)
	tangents := make([]vec3.T, n)

	var pointScale, tangentScale float32
	for i, t := range params {
		points[i] = Point(pointA, tangentA, pointB, tangentB, t)
		tangents[i] = Tangent(pointA, tangentA, pointB, tangentB, t)
		if !isFinite(&points[i]) || !isFinite(&tangents[i]) {
			return nil, errNonFiniteVector
		}
		pointScale = maxF(pointScale, points[i].Length())
		tangentScale = maxF(tangentScale, tangents[i].Length())
	}
	pointEps := maxF(pointScale, 1) * epsScale
	tangentEps := maxF(tangentScale, 1) * epsScale

	// Locate the first and last usable tangent, then replace (near) zero
	// tangents by the nearest valid one or by the secant of points.
	firstValid, lastValid := -1, -1
	for i := range tangents {
		if tangents[i].LengthSqr() > tangentEps*tangentEps {
			if firstValid == -1 {
				firstValid = i
			}
			lastValid = i
		}
	}
	if firstValid == -1 {
		// Every tangent is degenerate: derive directions from point secants.
		for i := 0; i < n; i++ {
			if s := nearestSecant(points, i, pointEps); s != nil {
				tangents[i] = *s
			}
		}
		// Constant curve: nothing defines a direction, use +X.
		for i := range tangents {
			if tangents[i].LengthSqr() <= pointEps*pointEps {
				tangents[i] = vec3.UnitX
			}
			tangents[i].Normalize()
		}
	} else {
		for i := firstValid - 1; i >= 0; i-- {
			tangents[i] = tangents[i+1]
		}
		for i := firstValid + 1; i <= lastValid; i++ {
			if tangents[i].LengthSqr() <= tangentEps*tangentEps {
				tangents[i] = tangents[i-1]
			}
		}
		for i := lastValid + 1; i < n; i++ {
			tangents[i] = tangents[i-1]
		}
		for i := range tangents {
			tangents[i].Normalize()
		}
	}

	// Build the initial frame from the requested up direction.
	initialUp := *up
	if initialUp.LengthSqr() <= tangentEps*tangentEps {
		initialUp = fallbackAxis(&tangents[0])
	}
	frames := make([]Frame, n)
	frames[0] = buildFrame(&points[0], &tangents[0], &initialUp)

	// Transport the frame from sample to sample with minimal twist.
	for i := 1; i < n; i++ {
		frames[i] = transport(&frames[i-1], &points[i], &tangents[i], pointEps, tangentEps)
	}
	return frames, nil
}

// nearestSecant returns the normalized direction from points[i] to the
// closest distinct point, searching outward in both directions.
func nearestSecant(points []vec3.T, i int, pointEps float32) *vec3.T {
	n := len(points)
	for d := 1; d < n; d++ {
		if j := i + d; j < n {
			s := points[j].Subed(&points[i])
			if s.LengthSqr() > pointEps*pointEps {
				s.Normalize()
				return &s
			}
		}
		if j := i - d; j >= 0 {
			s := points[i].Subed(&points[j])
			if s.LengthSqr() > pointEps*pointEps {
				s.Normalize()
				return &s
			}
		}
	}
	return nil
}

// Frames samples a rotation minimizing frame along the Hermite spline herm.
// See the package level Frames function for details.
func (herm *T) Frames(up *vec3.T, params []float32) ([]Frame, error) {
	return Frames(&herm.A.Point, &herm.A.Tangent, &herm.B.Point, &herm.B.Tangent, up, params)
}
