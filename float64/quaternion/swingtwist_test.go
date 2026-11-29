package quaternion

import (
	"math"
	"math/rand"
	"testing"

	"github.com/ungerik/go3d/float64/vec3"
)

const (
	// float64 accumulated error over a handful of operations.
	angleEps64 = 1e-10
	quatEps64  = 1e-12
)

// twistAngleOf64 extracts the signed rotation angle of a pure-twist
// quaternion around the given axis.
func twistAngleOf64(q *T, axis *vec3.T) float64 {
	return 2 * math.Atan2(q[0]*axis[0]+q[1]*axis[1]+q[2]*axis[2], q[3])
}

// swingAngleOf64 extracts the unsigned rotation angle of a quaternion.
func swingAngleOf64(q *T) float64 {
	return 2 * math.Acos(clampAngle(q[3], -1, 1))
}

// sameRotation64 reports whether two quaternions represent the same rotation.
func sameRotation64(a, b *T) bool {
	return math.Abs(Dot(a, b)) >= 1-quatEps64
}

// TestSwingTwistPureTwistClamp uses a 120 degree pure twist around the Z
// axis with a +-45 degree twist limit and checks that the output is clamped
// to exactly 45 degrees (in both signs).
func TestSwingTwistPureTwistClamp(t *testing.T) {
	axis := vec3.UnitZ
	var maxSwing float64 = math.Pi / 2
	var minTwist float64 = -math.Pi / 4
	var maxTwist float64 = math.Pi / 4

	for _, sign := range []float64{1, -1} {
		input := FromZAxisAngle(sign * 2 * math.Pi / 3) // +-120 degrees
		swing, twist, constrained, err := SwingTwist(&input, &axis, maxSwing, minTwist, maxTwist)
		if err != nil {
			t.Fatalf("SwingTwist returned error: %v", err)
		}

		twistAngle := twistAngleOf64(&twist, &axis)
		if math.Abs(twistAngle-sign*math.Pi/4) > angleEps64 {
			t.Errorf("sign %v: twist angle = %v, want %v", sign, twistAngle, sign*math.Pi/4)
		}
		// Pure twist input must produce no swing.
		if swingAngleOf64(&swing) > angleEps64 {
			t.Errorf("sign %v: swing angle = %v, want 0", sign, swingAngleOf64(&swing))
		}
		// The constrained quaternion must equal the +-45 degree Z rotation.
		want := FromZAxisAngle(sign * math.Pi / 4)
		if !sameRotation64(&constrained, &want) {
			t.Errorf("sign %v: constrained = %v, want rotation %v", sign, constrained, want)
		}
		if !constrained.IsUnitQuat(quatEps64) {
			t.Errorf("constrained is not a unit quaternion: norm %v", constrained.Norm())
		}
	}
}

// TestSwingTwistPureSwing checks a pure swing rotation (axis perpendicular
// to the bone axis): the twist must stay zero while the swing is limited.
func TestSwingTwistPureSwing(t *testing.T) {
	axis := vec3.UnitZ
	input := FromXAxisAngle(math.Pi / 3) // 60 degree swing around X

	// Wide limits: rotation is in range and must be preserved unchanged.
	swing, twist, constrained, err := SwingTwist(&input, &axis, math.Pi/2, -math.Pi/4, math.Pi/4)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if math.Abs(twistAngleOf64(&twist, &axis)) > angleEps64 {
		t.Errorf("twist angle = %v, want 0", twistAngleOf64(&twist, &axis))
	}
	if math.Abs(swingAngleOf64(&swing)-math.Pi/3) > angleEps64 {
		t.Errorf("swing angle = %v, want %v", swingAngleOf64(&swing), math.Pi/3)
	}
	if !sameRotation64(&constrained, &input) {
		t.Errorf("in-range swing changed: got %v, want %v", constrained, input)
	}

	// Tight swing limit of 30 degrees.
	swing, _, constrained, err = SwingTwist(&input, &axis, math.Pi/6, -math.Pi/4, math.Pi/4)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if math.Abs(swingAngleOf64(&swing)-math.Pi/6) > angleEps64 {
		t.Errorf("clamped swing angle = %v, want %v", swingAngleOf64(&swing), math.Pi/6)
	}
	want := FromXAxisAngle(math.Pi / 6)
	if !sameRotation64(&constrained, &want) {
		t.Errorf("clamped constrained = %v, want rotation %v", constrained, want)
	}
}

// TestSwingTwistInRangeEquivalence verifies that poses inside all limits are
// returned as an equivalent rotation, including the swing*twist recomposition.
func TestSwingTwistInRangeEquivalence(t *testing.T) {
	axis := vec3.T{1 / math.Sqrt2, 1 / math.Sqrt2, 0}
	rng := rand.New(rand.NewSource(1))

	for i := 0; i < 200; i++ {
		// Random rotation axis and angle within the limits.
		randomAxis := vec3.T{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		angle := (rng.Float64()*2 - 1) * math.Pi / 3
		input := FromAxisAngle(&randomAxis, angle)

		swing, twist, constrained, err := SwingTwist(&input, &axis, math.Pi, -math.Pi, math.Pi)
		if err != nil {
			t.Fatalf("iteration %d: %v", i, err)
		}
		if !sameRotation64(&constrained, &input) {
			t.Fatalf("iteration %d: in-range rotation changed: got %v, want %v", i, constrained, input)
		}
		recomposed := Mul(&swing, &twist)
		if !sameRotation64(&recomposed, &input) {
			t.Fatalf("iteration %d: swing*twist = %v, want %v", i, recomposed, input)
		}
		if !swing.IsUnitQuat(quatEps64) || !twist.IsUnitQuat(quatEps64) || !constrained.IsUnitQuat(quatEps64) {
			t.Fatalf("iteration %d: non-unit output: %v %v %v", i, swing, twist, constrained)
		}
	}
}

// TestSwingTwistSignEquivalence verifies that q and -q give identical results.
func TestSwingTwistSignEquivalence(t *testing.T) {
	axis := vec3.UnitZ
	input := FromAxisAngle(&vec3.T{1, 2, 3}, 1.7)
	negated := input.Negated()

	_, _, a, errA := SwingTwist(&input, &axis, 0.7, -0.5, 0.9)
	_, _, b, errB := SwingTwist(&negated, &axis, 0.7, -0.5, 0.9)
	if errA != nil || errB != nil {
		t.Fatalf("unexpected errors: %v %v", errA, errB)
	}
	for i := 0; i < 4; i++ {
		if math.Abs(a[i]-b[i]) > quatEps64 {
			t.Fatalf("q and -q produced different results: %v vs %v", a, b)
		}
	}
}

// TestSwingTwistNear180 checks rotations close to and at 180 degrees,
// where a naive Euler or atan2 based decomposition becomes singular.
func TestSwingTwistNear180(t *testing.T) {
	axis := vec3.UnitZ

	// 180 degree twist around the bone axis: must stay finite and be clamped
	// to one of the twist limits. At the exact pole sin/cos(pi/2) rounding
	// makes the sign ambiguous, so either limit is acceptable.
	flip := FromZAxisAngle(math.Pi)
	swing, twist, constrained, err := SwingTwist(&flip, &axis, math.Pi/2, -math.Pi/4, math.Pi/4)
	if err != nil {
		t.Fatalf("180 degree twist returned error: %v", err)
	}
	for i := 0; i < 4; i++ {
		if math.IsNaN(swing[i]) || math.IsInf(swing[i], 0) ||
			math.IsNaN(twist[i]) || math.IsInf(twist[i], 0) ||
			math.IsNaN(constrained[i]) || math.IsInf(constrained[i], 0) {
			t.Fatalf("non-finite output for 180 degree twist: %v %v %v", swing, twist, constrained)
		}
	}
	if math.Abs(math.Abs(twistAngleOf64(&twist, &axis))-math.Pi/4) > angleEps64 {
		t.Errorf("180 degree twist clamped to %v, want +-%v", twistAngleOf64(&twist, &axis), math.Pi/4)
	}

	// Deterministic near-180 twists on either side of the pole must clamp
	// to the corresponding signed limit.
	for _, sign := range []float64{1, -1} {
		input := FromZAxisAngle(sign * (math.Pi - 1e-6))
		_, twist, _, err := SwingTwist(&input, &axis, math.Pi/2, -math.Pi/4, math.Pi/4)
		if err != nil {
			t.Fatalf("near-180 twist returned error: %v", err)
		}
		if math.Abs(twistAngleOf64(&twist, &axis)-sign*math.Pi/4) > angleEps64 {
			t.Errorf("sign %v: near-180 twist clamped to %v, want %v", sign, twistAngleOf64(&twist, &axis), sign*math.Pi/4)
		}
	}

	// Almost 180 degree swing around an axis perpendicular to the bone axis.
	for _, delta := range []float64{1e-9, 1e-6, 1e-3} {
		input := FromXAxisAngle(math.Pi - delta)
		swing, twist, constrained, err := SwingTwist(&input, &axis, math.Pi/2, -math.Pi, math.Pi)
		if err != nil {
			t.Fatalf("delta %v: %v", delta, err)
		}
		for i := 0; i < 4; i++ {
			if math.IsNaN(swing[i]) || math.IsInf(swing[i], 0) ||
				math.IsNaN(twist[i]) || math.IsInf(twist[i], 0) ||
				math.IsNaN(constrained[i]) || math.IsInf(constrained[i], 0) {
				t.Fatalf("delta %v: non-finite output", delta)
			}
		}
		if math.Abs(twistAngleOf64(&twist, &axis)) > angleEps64 {
			t.Errorf("delta %v: twist = %v, want 0", delta, twistAngleOf64(&twist, &axis))
		}
		if math.Abs(swingAngleOf64(&swing)-math.Pi/2) > angleEps64 {
			t.Errorf("delta %v: swing = %v, want %v", delta, swingAngleOf64(&swing), math.Pi/2)
		}
	}
}

// TestSwingTwistZeroRanges verifies that zero angle ranges remove the
// corresponding degree of freedom completely.
func TestSwingTwistZeroRanges(t *testing.T) {
	axis := vec3.UnitZ
	input := FromAxisAngle(&vec3.T{1, 1, 1}, 1.2)

	_, _, constrained, err := SwingTwist(&input, &axis, 0, 0, 0)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	for i := 0; i < 4; i++ {
		if math.Abs(constrained[i]-Ident[i]) > quatEps64 {
			t.Fatalf("zero ranges produced %v, want identity %v", constrained, Ident)
		}
	}

	// Twist-only range zero, swing still allowed: pure twist input -> identity.
	twistInput := FromZAxisAngle(0.9)
	_, twist, constrained, err := SwingTwist(&twistInput, &axis, math.Pi/2, 0, 0)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if math.Abs(twistAngleOf64(&twist, &axis)) > angleEps64 {
		t.Errorf("zero twist range produced twist angle %v", twistAngleOf64(&twist, &axis))
	}
	if !sameRotation64(&constrained, &Ident) {
		t.Errorf("zero twist range produced %v, want identity", constrained)
	}
}

// TestSwingTwistInvalidInput checks all invalid input paths.
func TestSwingTwistInvalidInput(t *testing.T) {
	axis := vec3.UnitZ
	valid := FromZAxisAngle(0.5)

	// Zero and non-finite axis.
	if _, _, _, err := SwingTwist(&valid, &vec3.Zero, 1, -1, 1); err != ErrInvalidAxis {
		t.Errorf("zero axis: got %v, want ErrInvalidAxis", err)
	}
	nanAxis := vec3.T{math.NaN(), 0, 0}
	if _, _, _, err := SwingTwist(&valid, &nanAxis, 1, -1, 1); err != ErrNonFiniteInput {
		t.Errorf("NaN axis: got %v, want ErrNonFiniteInput", err)
	}
	infAxis := vec3.T{math.Inf(1), 0, 0}
	if _, _, _, err := SwingTwist(&valid, &infAxis, 1, -1, 1); err != ErrNonFiniteInput {
		t.Errorf("Inf axis: got %v, want ErrNonFiniteInput", err)
	}

	// Zero and non-finite quaternion.
	if _, _, _, err := SwingTwist(&Zero, &axis, 1, -1, 1); err != ErrInvalidQuaternion {
		t.Errorf("zero quaternion: got %v, want ErrInvalidQuaternion", err)
	}
	nanQuat := T{math.NaN(), 0, 0, 1}
	if _, _, _, err := SwingTwist(&nanQuat, &axis, 1, -1, 1); err != ErrNonFiniteInput {
		t.Errorf("NaN quaternion: got %v, want ErrNonFiniteInput", err)
	}
	infQuat := T{0, 0, 0, math.Inf(-1)}
	if _, _, _, err := SwingTwist(&infQuat, &axis, 1, -1, 1); err != ErrNonFiniteInput {
		t.Errorf("Inf quaternion: got %v, want ErrNonFiniteInput", err)
	}

	// Invalid angle ranges and non-finite angles.
	if _, _, _, err := SwingTwist(&valid, &axis, -1, -1, 1); err != ErrInvalidSwingAngle {
		t.Errorf("negative swing: got %v, want ErrInvalidSwingAngle", err)
	}
	if _, _, _, err := SwingTwist(&valid, &axis, 1, 1, -1); err != ErrInvalidTwistAngle {
		t.Errorf("inverted twist range: got %v, want ErrInvalidTwistAngle", err)
	}
	if _, _, _, err := SwingTwist(&valid, &axis, math.NaN(), -1, 1); err != ErrNonFiniteInput {
		t.Errorf("NaN swing angle: got %v, want ErrNonFiniteInput", err)
	}
	if _, _, _, err := SwingTwist(&valid, &axis, 1, math.Inf(1), 1); err != ErrNonFiniteInput {
		t.Errorf("Inf twist angle: got %v, want ErrNonFiniteInput", err)
	}
}

// TestSwingTwistNonUnitInput verifies that non-unit axis and quaternion
// inputs are normalized internally.
func TestSwingTwistNonUnitInput(t *testing.T) {
	axis := vec3.T{0, 0, 3.7} // non-unit Z axis
	input := FromZAxisAngle(0.6)
	// Scale all components so the quaternion is no longer unit length.
	nonUnit := T{input[0] * 2.5, input[1] * 2.5, input[2] * 2.5, input[3] * 2.5}

	swing, twist, constrained, err := SwingTwist(&nonUnit, &axis, math.Pi, -math.Pi, math.Pi)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if !swing.IsUnitQuat(quatEps64) || !twist.IsUnitQuat(quatEps64) || !constrained.IsUnitQuat(quatEps64) {
		t.Fatalf("non-unit input did not yield unit output: %v %v %v", swing, twist, constrained)
	}
	unitInput := FromZAxisAngle(0.6)
	if !sameRotation64(&constrained, &unitInput) {
		t.Errorf("normalized input mismatch: got %v, want %v", constrained, unitInput)
	}
}
