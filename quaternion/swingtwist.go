package quaternion

import (
	"errors"

	math "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
)

// Input validation errors returned by SwingTwist.
var (
	// ErrNonFiniteInput is returned when a quaternion component,
	// an axis component or an angle is NaN or +/-Inf.
	ErrNonFiniteInput = errors.New("quaternion: non-finite input")

	// ErrInvalidAxis is returned when the bone axis is the zero vector.
	ErrInvalidAxis = errors.New("quaternion: invalid rotation axis")

	// ErrInvalidQuaternion is returned when the quaternion is the zero quaternion
	// and can therefore not be normalized.
	ErrInvalidQuaternion = errors.New("quaternion: zero quaternion can not be normalized")

	// ErrInvalidSwingAngle is returned when the maximum swing angle is negative.
	ErrInvalidSwingAngle = errors.New("quaternion: maximum swing angle must not be negative")

	// ErrInvalidTwistAngle is returned when the minimum twist angle
	// is greater than the maximum twist angle.
	ErrInvalidTwistAngle = errors.New("quaternion: minimum twist angle is greater than maximum twist angle")
)

// Numerical thresholds used by the swing/twist decomposition.
const (
	// swingTwistEps guards the normalization of a degenerate twist quaternion.
	swingTwistEps = 1e-20
	// swingTwistAxisEps determines when the swing rotation axis
	// is considered zero (the swing angle is zero in that case).
	swingTwistAxisEps = 1e-8
)

// isFinite reports whether x is neither NaN nor +/-Inf.
// fmath does not provide IsNaN/IsInf, so the check is done directly.
func isFinite(x float32) bool {
	return x == x && x >= -math.MaxFloat32 && x <= math.MaxFloat32
}

// quatFromAxisAngle builds a unit quaternion for a rotation of angle
// around the already normalized unit vector axis.
func quatFromAxisAngle(axis *vec3.T, angle float32) T {
	half := angle * 0.5
	sin := math.Sin(half)
	return T{axis[0] * sin, axis[1] * sin, axis[2] * sin, math.Cos(half)}
}

// clampAngle clamps x to the interval [min, max].
func clampAngle(x, min, max float32) float32 {
	if x < min {
		return min
	}
	if x > max {
		return max
	}
	return x
}

// SwingTwist decomposes the rotation of quat relative to the identity pose
// into a swing and a twist component around the unit bone axis and returns
// both components plus the recomposed, limit-constrained unit quaternion:
//
//	quat == swing * twist   (up to quaternion sign)
//
// The twist quaternion rotates around axis only, while the swing quaternion
// rotates around an axis perpendicular to it. This decomposition stays well
// defined near pole positions (close to 180 degree rotations), avoiding the
// discontinuities of directly constrained Euler angles.
//
// maxSwingAngle limits the swing magnitude to [0, maxSwingAngle] (values
// greater than pi are treated as pi). The signed twist angle is limited to
// [minTwistAngle, maxTwistAngle]. A zero angle range removes that degree of
// freedom completely.
//
// If the original pose is within all limits then the constrained quaternion
// represents the same rotation as quat (it may be quat or -quat).
//
// q and -q always produce identical results because the input is normalized
// and canonicalized to a non-negative scalar part first.
//
// An error is returned for non-finite input, a zero axis, a zero quaternion
// or invalid angle ranges; the returned quaternions are Zero in that case.
func SwingTwist(quat *T, axis *vec3.T, maxSwingAngle, minTwistAngle, maxTwistAngle float32) (swing, twist, constrained T, err error) {
	// Validate finiteness of every input value.
	for i := 0; i < 4; i++ {
		if !isFinite(quat[i]) {
			return Zero, Zero, Zero, ErrNonFiniteInput
		}
	}
	for i := 0; i < 3; i++ {
		if !isFinite(axis[i]) {
			return Zero, Zero, Zero, ErrNonFiniteInput
		}
	}
	if !isFinite(maxSwingAngle) || !isFinite(minTwistAngle) || !isFinite(maxTwistAngle) {
		return Zero, Zero, Zero, ErrNonFiniteInput
	}
	if maxSwingAngle < 0 {
		return Zero, Zero, Zero, ErrInvalidSwingAngle
	}
	if minTwistAngle > maxTwistAngle {
		return Zero, Zero, Zero, ErrInvalidTwistAngle
	}
	if axis.LengthSqr() == 0 {
		return Zero, Zero, Zero, ErrInvalidAxis
	}
	if quat.Norm() == 0 {
		return Zero, Zero, Zero, ErrInvalidQuaternion
	}

	// Work on normalized copies so non-unit input is handled gracefully.
	q := quat.Normalized()
	boneAxis := axis.Normalized()

	// Canonicalize: q and -q represent the same rotation. Choosing a
	// non-negative scalar part makes the result sign-independent and keeps
	// the extracted signed twist angle in [-pi, pi].
	if q[3] < 0 {
		q = q.Negated()
	}

	// Twist is the projection of the quaternion vector part onto the bone
	// axis, keeping the scalar part.
	projection := vec3.Dot(&vec3.T{q[0], q[1], q[2]}, &boneAxis)
	twist = T{
		boneAxis[0] * projection,
		boneAxis[1] * projection,
		boneAxis[2] * projection,
		q[3],
	}
	twistNorm := math.Sqrt(twist.Norm())
	if twistNorm < swingTwistEps {
		// The rotation axis is perpendicular to the bone axis (or the
		// rotation is exactly 180 degrees around such an axis): there is
		// no well-defined twist, use the identity instead of dividing by
		// zero and producing NaN.
		twist = Ident
	} else {
		invTwistNorm := 1 / twistNorm
		for i := 0; i < 4; i++ {
			twist[i] *= invTwistNorm
		}
	}

	// swing = q * twist^-1 leaves only rotation around an axis
	// perpendicular to the bone axis.
	inverseTwist := twist.Inverted()
	swing = Mul(&q, &inverseTwist)
	swing = swing.Normalized()

	// Extract the signed twist angle in [-pi, pi] from the twist quaternion.
	twistAngle := 2 * math.Atan2(
		twist[0]*boneAxis[0]+twist[1]*boneAxis[1]+twist[2]*boneAxis[2],
		twist[3],
	)
	// The swing angle is in [0, pi]. Clamp the acos argument against
	// rounding error.
	swingAngle := 2 * math.Acos(clampAngle(swing[3], -1, 1))
	if swingAngle > math.Pi {
		swingAngle = math.Pi
	}

	// Apply the limits.
	if maxSwingAngle > math.Pi {
		maxSwingAngle = math.Pi
	}
	twistAngle = clampAngle(twistAngle, minTwistAngle, maxTwistAngle)
	swingAngle = clampAngle(swingAngle, 0, maxSwingAngle)

	// Rebuild the swing quaternion from its (clamped) angle and the
	// original swing axis.
	var swingAxis vec3.T
	vectorLength := math.Sqrt(swing[0]*swing[0] + swing[1]*swing[1] + swing[2]*swing[2])
	if vectorLength < swingTwistAxisEps {
		// Zero swing angle: the axis is irrelevant, use any unit vector
		// perpendicular to the bone axis.
		helper := vec3.UnitX
		if math.Abs(boneAxis[0]) > 0.9 {
			helper = vec3.UnitY
		}
		perpendicular := vec3.Cross(&boneAxis, &helper)
		swingAxis = perpendicular.Normalized()
	} else {
		invVectorLength := 1 / vectorLength
		swingAxis = vec3.T{
			swing[0] * invVectorLength,
			swing[1] * invVectorLength,
			swing[2] * invVectorLength,
		}
	}
	swing = quatFromAxisAngle(&swingAxis, swingAngle)
	twist = quatFromAxisAngle(&boneAxis, twistAngle)

	constrained = Mul(&swing, &twist)
	return swing, twist, constrained, nil
}

// SwingTwist decomposes the quaternion rotation into a swing and a twist
// component around the unit bone axis and returns both components together
// with the limit-constrained unit quaternion.
// See the package-level SwingTwist function for details.
func (quat *T) SwingTwist(axis *vec3.T, maxSwingAngle, minTwistAngle, maxTwistAngle float32) (swing, twist, constrained T, err error) {
	return SwingTwist(quat, axis, maxSwingAngle, minTwistAngle, maxTwistAngle)
}
