package quaternion

import (
	"errors"

	math "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
	stdmath "math"
)

var (
	// ErrLookRotationNonFinite is returned by LookRotation when a component of
	// forward or up is NaN or infinite.
	ErrLookRotationNonFinite = errors.New("quaternion: forward and up must be finite")

	// ErrLookRotationZeroForward is returned by LookRotation when forward has
	// zero length and therefore does not define a direction.
	ErrLookRotationZeroForward = errors.New("quaternion: forward must not be zero")
)

// lookRotationParallelEpsilon is the sine of the smallest angle between
// forward and up for which their cross product is considered well defined.
// Below it the reference up direction is replaced by a fallback world axis,
// because the up direction is then numerically indistinguishable from forward.
const lookRotationParallelEpsilon = 1e-4

// lookRotationFallbackDotLimit is the largest absolute dot product with the
// normalized forward direction that a fallback world axis may have.
const lookRotationFallbackDotLimit = 0.9

// Basis is an orthonormal, right-handed orientation frame.
//
// Right is the world direction of the local +X axis, Up of the local +Y axis
// and Forward of the local -Z axis. The three vectors are mutually orthogonal
// unit vectors and Right x Up = -Forward, so the proper rotation matrix whose
// columns are Right, Up and -Forward is right-handed.
type Basis struct {
	Right   vec3.T
	Up      vec3.T
	Forward vec3.T
}

// LookRotation returns the orientation that looks along forward while keeping
// the local up axis as close as possible to the reference up direction.
//
// The convention is that the local -Z axis is forward and the local +Y axis is
// up. The returned quaternion is a unit quaternion and the returned Basis holds
// the world directions of the local +X (Right), +Y (Up) and -Z (Forward) axes.
// The length of forward is ignored; only its direction matters.
//
// up does not have to be orthogonal to forward. Its component along forward is
// removed (Gram-Schmidt orthogonalization) before the frame is built, so a
// tilted head direction keeps its sideways lean instead of rolling the frame.
//
// When up is zero or nearly parallel to forward, it cannot define the head
// direction. In that case LookRotation chooses a deterministic fallback world
// axis: the first of +Z, +X, +Y whose absolute dot product with forward is less
// than 0.9. The fallback keeps the frame orthonormal and right-handed, and the
// same input always produces the same frame.
//
// A zero forward direction returns ErrLookRotationZeroForward and non-finite
// input returns ErrLookRotationNonFinite. On error the returned quaternion and
// basis are zero values.
//
// Both q and -q describe the same orientation. The returned quaternion is
// canonicalized to make the result deterministic: its scalar part is non-negative,
// and if the scalar part is exactly zero, the largest-magnitude vector
// component is non-negative. Components that would be negative zero are
// returned as positive zero.
func LookRotation(forward, up *vec3.T) (T, Basis, error) {
	for i := 0; i < 3; i++ {
		if !isFiniteFloat32(forward[i]) || !isFiniteFloat32(up[i]) {
			return Zero, Basis{}, ErrLookRotationNonFinite
		}
	}

	f, ok := normalizeLookRotationVec(forward)
	if !ok {
		return Zero, Basis{}, ErrLookRotationZeroForward
	}

	u, ok := normalizeLookRotationVec(up)
	if !ok {
		// A zero up leaves the head direction unspecified; fall back rather than
		// fail, so callers without an up hint still get a stable orientation.
		u = lookRotationFallbackUp(&f)
	} else if crossFU := vec3.Cross(&f, &u); crossFU.Length() <= lookRotationParallelEpsilon {
		// up is numerically parallel to forward and cannot define the head
		// direction.
		u = lookRotationFallbackUp(&f)
	} else {
		// Remove the part of up that points along forward. Comparing the cross
		// product length instead of a dot product against 1 avoids cancellation
		// close to parallel.
		dot := vec3.Dot(&f, &u)
		u[0] -= f[0] * dot
		u[1] -= f[1] * dot
		u[2] -= f[2] * dot
		if orthogonalUp, ok := normalizeLookRotationVec(&u); ok {
			u = orthogonalUp
		} else {
			u = lookRotationFallbackUp(&f)
		}
	}

	// right = forward x up is orthogonal to both. Recomputing up as right x
	// forward removes the last rounding residue and keeps the frame orthonormal.
	right, _ := normalizeLookRotationVec(&vec3.T{
		f[1]*u[2] - f[2]*u[1],
		f[2]*u[0] - f[0]*u[2],
		f[0]*u[1] - f[1]*u[0],
	})

	upOut, ok := normalizeLookRotationVec(&vec3.T{
		right[1]*f[2] - right[2]*f[1],
		right[2]*f[0] - right[0]*f[2],
		right[0]*f[1] - right[1]*f[0],
	})
	if !ok {
		// Unreachable for unit, orthogonal f and right.
		upOut = u
	}

	q := lookRotationQuaternion(&right, &upOut, &f)
	q = canonicalLookRotationQuat(q)

	return q, Basis{
		Right:   cleanLookRotationVec(right),
		Up:      cleanLookRotationVec(upOut),
		Forward: cleanLookRotationVec(f),
	}, nil
}

// cleanLookRotationVec turns negative zero components into positive zero, so
// equal frames compare and print identically.
func cleanLookRotationVec(v vec3.T) vec3.T {
	for i := 0; i < 3; i++ {
		if v[i] == 0 {
			v[i] = 0
		}
	}
	return v
}

// lookRotationFallbackUp returns a deterministic up direction perpendicular to
// the unit forward vector f. f must be finite and non-zero.
func lookRotationFallbackUp(f *vec3.T) vec3.T {
	axes := [...]vec3.T{vec3.UnitZ, vec3.UnitX, vec3.UnitY}
	axis := vec3.UnitX
	for i := range axes {
		if math.Abs(vec3.Dot(f, &axes[i])) < lookRotationFallbackDotLimit {
			axis = axes[i]
			break
		}
	}
	dot := vec3.Dot(f, &axis)
	candidate := vec3.T{
		axis[0] - f[0]*dot,
		axis[1] - f[1]*dot,
		axis[2] - f[2]*dot,
	}
	if up, ok := normalizeLookRotationVec(&candidate); ok {
		return up
	}
	// Unreachable: the fallback axis is not parallel to f.
	return vec3.UnitX
}

// normalizeLookRotationVec normalizes v after scaling by its largest component,
// so very small and very large finite vectors normalize without overflow,
// underflow or loss of direction. It returns false for zero and non-finite
// vectors.
func normalizeLookRotationVec(v *vec3.T) (vec3.T, bool) {
	largest := math.Abs(v[0])
	if a := math.Abs(v[1]); a > largest {
		largest = a
	}
	if a := math.Abs(v[2]); a > largest {
		largest = a
	}
	if largest == 0 || !isFiniteFloat32(largest) {
		return vec3.Zero, false
	}
	scaled := vec3.T{v[0] / largest, v[1] / largest, v[2] / largest}
	length := math.Sqrt(scaled.LengthSqr())
	if length == 0 || !isFiniteFloat32(length) {
		return vec3.Zero, false
	}
	return vec3.T{scaled[0] / length, scaled[1] / length, scaled[2] / length}, true
}

// lookRotationQuaternion converts a right-handed basis (Right, Up, -Forward)
// into a unit quaternion using Shepperd's method. right, up and forward are
// orthonormal.
func lookRotationQuaternion(right, up, forward *vec3.T) T {
	// Rotation matrix entries. Column 0 is the image of local +X, column 1 of
	// local +Y and column 2 of local +Z (= -Forward).
	m00, m10, m20 := right[0], right[1], right[2]
	m01, m11, m21 := up[0], up[1], up[2]
	m02, m12, m22 := -forward[0], -forward[1], -forward[2]

	trace := m00 + m11 + m22
	var q T
	switch {
	case trace > 0:
		s := math.Sqrt(trace + 1)
		inv := 0.5 / s
		q = T{
			(m21 - m12) * inv,
			(m02 - m20) * inv,
			(m10 - m01) * inv,
			0.5 * s,
		}
	case m00 > m11 && m00 > m22:
		s := math.Sqrt(1 + m00 - m11 - m22)
		inv := 0.5 / s
		q = T{
			0.5 * s,
			(m10 + m01) * inv,
			(m02 + m20) * inv,
			(m21 - m12) * inv,
		}
	case m11 > m22:
		s := math.Sqrt(1 + m11 - m00 - m22)
		inv := 0.5 / s
		q = T{
			(m10 + m01) * inv,
			0.5 * s,
			(m21 + m12) * inv,
			(m02 - m20) * inv,
		}
	default:
		s := math.Sqrt(1 + m22 - m00 - m11)
		inv := 0.5 / s
		q = T{
			(m02 + m20) * inv,
			(m21 + m12) * inv,
			0.5 * s,
			(m10 - m01) * inv,
		}
	}
	return q.Normalized()
}

// canonicalLookRotationQuat makes q and -q produce the same canonical result.
func canonicalLookRotationQuat(q T) T {
	if q[3] < 0 {
		return T{-q[0], -q[1], -q[2], -q[3]}
	}
	if q[3] == 0 {
		largest := math.Abs(q[0])
		index := 0
		for i := 1; i < 3; i++ {
			if a := math.Abs(q[i]); a > largest {
				largest = a
				index = i
			}
		}
		if q[index] < 0 {
			return T{-q[0], -q[1], -q[2], -q[3]}
		}
	}
	for i := 0; i < 4; i++ {
		if q[i] == 0 {
			q[i] = 0
		}
	}
	return q
}

func isFiniteFloat32(f float32) bool {
	return !stdmath.IsNaN(float64(f)) && !stdmath.IsInf(float64(f), 0)
}
