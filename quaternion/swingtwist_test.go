package quaternion

import (
	"math"
	"math/rand"
	"testing"

	fmath "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
)

const (
	// float32 accumulated error over a handful of operations.
	angleEps = 1e-4
	quatEps  = 2e-4
)

// nan32 and inf32 construct special float32 values, fmath has no NaN/Inf helpers.
func nan32() float32 { return math.Float32frombits(0x7fc00000) }
func inf32() float32 { return math.Float32frombits(0x7f800000) }

// twistAngleOf extracts the signed rotation angle of a pure-twist
// quaternion around the given axis.
func twistAngleOf(q *T, axis *vec3.T) float32 {
	return 2 * fmath.Atan2(q[0]*axis[0]+q[1]*axis[1]+q[2]*axis[2], q[3])
}

// swingAngleOf extracts the unsigned rotation angle of a quaternion.
func swingAngleOf(q *T) float32 {
	return 2 * fmath.Acos(clampAngle(q[3], -1, 1))
}

// sameRotation reports whether two quaternions represent the same rotation.
func sameRotation(a, b *T) bool {
	d := fmath.Abs(Dot(a, b))
	return d >= 1-quatEps
}

// TestSwingTwistPureTwistClamp uses a 120 degree pure twist around the Z
// axis with a +-45 degree twist limit and checks that the output is clamped
// to exactly 45 degrees (in both signs).
func TestSwingTwistPureTwistClamp(t *testing.T) {
	axis := vec3.UnitZ
	var maxSwing float32 = fmath.Pi / 2
	var minTwist float32 = -fmath.Pi / 4
	var maxTwist float32 = fmath.Pi / 4

	for _, sign := range []float32{1, -1} {
		input := FromZAxisAngle(sign * 2 * fmath.Pi / 3) // +-120 degrees
		swing, twist, constrained, err := SwingTwist(&input, &axis, maxSwing, minTwist, maxTwist)
		if err != nil {
			t.Fatalf("SwingTwist returned error: %v", err)
		}

		twistAngle := twistAngleOf(&twist, &axis)
		if fmath.Abs(twistAngle-sign*fmath.Pi/4) > angleEps {
			t.Errorf("sign %v: twist angle = %v, want %v", sign, twistAngle, sign*fmath.Pi/4)
		}
		// Pure twist input must produce no swing.
		if swingAngleOf(&swing) > angleEps {
			t.Errorf("sign %v: swing angle = %v, want 0", sign, swingAngleOf(&swing))
		}
		// The constrained quaternion must equal the +-45 degree Z rotation.
		want := FromZAxisAngle(sign * fmath.Pi / 4)
		if !sameRotation(&constrained, &want) {
			t.Errorf("sign %v: constrained = %v, want rotation %v", sign, constrained, want)
		}
		if !constrained.IsUnitQuat(quatEps) {
			t.Errorf("constrained is not a unit quaternion: norm %v", constrained.Norm())
		}
	}
}

// TestSwingTwistPureSwing checks a pure swing rotation (axis perpendicular
// to the bone axis): the twist must stay zero while the swing is limited.
func TestSwingTwistPureSwing(t *testing.T) {
	axis := vec3.UnitZ
	input := FromXAxisAngle(fmath.Pi / 3) // 60 degree swing around X

	// Wide limits: rotation is in range and must be preserved unchanged.
	swing, twist, constrained, err := SwingTwist(&input, &axis, fmath.Pi/2, -fmath.Pi/4, fmath.Pi/4)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if fmath.Abs(twistAngleOf(&twist, &axis)) > angleEps {
		t.Errorf("twist angle = %v, want 0", twistAngleOf(&twist, &axis))
	}
	if fmath.Abs(swingAngleOf(&swing)-fmath.Pi/3) > angleEps {
		t.Errorf("swing angle = %v, want %v", swingAngleOf(&swing), fmath.Pi/3)
	}
	if !sameRotation(&constrained, &input) {
		t.Errorf("in-range swing changed: got %v, want %v", constrained, input)
	}

	// Tight swing limit of 30 degrees.
	swing, _, constrained, err = SwingTwist(&input, &axis, fmath.Pi/6, -fmath.Pi/4, fmath.Pi/4)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if fmath.Abs(swingAngleOf(&swing)-fmath.Pi/6) > angleEps {
		t.Errorf("clamped swing angle = %v, want %v", swingAngleOf(&swing), fmath.Pi/6)
	}
	want := FromXAxisAngle(fmath.Pi / 6)
	if !sameRotation(&constrained, &want) {
		t.Errorf("clamped constrained = %v, want rotation %v", constrained, want)
	}
}

// TestSwingTwistInRangeEquivalence verifies that poses inside all limits are
// returned as an equivalent rotation, including the swing*twist recomposition.
func TestSwingTwistInRangeEquivalence(t *testing.T) {
	axis := vec3.T{1 / fmath.Sqrt2, 1 / fmath.Sqrt2, 0}
	rng := rand.New(rand.NewSource(1))

	for i := 0; i < 200; i++ {
		// Random rotation axis and angle within the limits.
		randomAxis := vec3.T{rng.Float32()*2 - 1, rng.Float32()*2 - 1, rng.Float32()*2 - 1}
		angle := (rng.Float32()*2 - 1) * fmath.Pi / 3
		input := FromAxisAngle(&randomAxis, angle)

		swing, twist, constrained, err := SwingTwist(&input, &axis, fmath.Pi, -fmath.Pi, fmath.Pi)
		if err != nil {
			t.Fatalf("iteration %d: %v", i, err)
		}
		if !sameRotation(&constrained, &input) {
			t.Fatalf("iteration %d: in-range rotation changed: got %v, want %v", i, constrained, input)
		}
		recomposed := Mul(&swing, &twist)
		if !sameRotation(&recomposed, &input) {
			t.Fatalf("iteration %d: swing*twist = %v, want %v", i, recomposed, input)
		}
		if !swing.IsUnitQuat(quatEps) || !twist.IsUnitQuat(quatEps) || !constrained.IsUnitQuat(quatEps) {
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
		if fmath.Abs(a[i]-b[i]) > quatEps {
			t.Fatalf("q and -q produced different results: %v vs %v", a, b)
		}
	}
}

// TestSwingTwistNear180 checks rotations close to and at 180 degrees,
// where a naive Euler or atan2 based decomposition becomes singular.
func TestSwingTwistNear180(t *testing.T) {
	axis := vec3.UnitZ

	// 180 degree twist around the bone axis: must stay finite and be clamped
	// to one of the twist limits. At the exact pole the float32 rounding of
	// sin/cos(pi/2) makes the sign ambiguous, so either limit is acceptable.
	flip := FromZAxisAngle(fmath.Pi)
	swing, twist, constrained, err := SwingTwist(&flip, &axis, fmath.Pi/2, -fmath.Pi/4, fmath.Pi/4)
	if err != nil {
		t.Fatalf("180 degree twist returned error: %v", err)
	}
	for i := 0; i < 4; i++ {
		if !isFinite(swing[i]) || !isFinite(twist[i]) || !isFinite(constrained[i]) {
			t.Fatalf("non-finite output for 180 degree twist: %v %v %v", swing, twist, constrained)
		}
	}
	if fmath.Abs(fmath.Abs(twistAngleOf(&twist, &axis))-fmath.Pi/4) > angleEps {
		t.Errorf("180 degree twist clamped to %v, want +-%v", twistAngleOf(&twist, &axis), fmath.Pi/4)
	}

	// Deterministic near-180 twists on either side of the pole must clamp
	// to the corresponding signed limit.
	for _, sign := range []float32{1, -1} {
		input := FromZAxisAngle(sign * (fmath.Pi - 1e-3))
		_, twist, _, err := SwingTwist(&input, &axis, fmath.Pi/2, -fmath.Pi/4, fmath.Pi/4)
		if err != nil {
			t.Fatalf("near-180 twist returned error: %v", err)
		}
		if fmath.Abs(twistAngleOf(&twist, &axis)-sign*fmath.Pi/4) > angleEps {
			t.Errorf("sign %v: near-180 twist clamped to %v, want %v", sign, twistAngleOf(&twist, &axis), sign*fmath.Pi/4)
		}
	}

	// Almost 180 degree swing around an axis perpendicular to the bone axis.
	for _, delta := range []float32{1e-7, 1e-4, 1e-2} {
		input := FromXAxisAngle(fmath.Pi - delta)
		swing, twist, constrained, err := SwingTwist(&input, &axis, fmath.Pi/2, -fmath.Pi, fmath.Pi)
		if err != nil {
			t.Fatalf("delta %v: %v", delta, err)
		}
		for i := 0; i < 4; i++ {
			if !isFinite(swing[i]) || !isFinite(twist[i]) || !isFinite(constrained[i]) {
				t.Fatalf("delta %v: non-finite output", delta)
			}
		}
		if fmath.Abs(twistAngleOf(&twist, &axis)) > angleEps {
			t.Errorf("delta %v: twist = %v, want 0", delta, twistAngleOf(&twist, &axis))
		}
		if fmath.Abs(swingAngleOf(&swing)-fmath.Pi/2) > angleEps {
			t.Errorf("delta %v: swing = %v, want %v", delta, swingAngleOf(&swing), fmath.Pi/2)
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
		if fmath.Abs(constrained[i]-Ident[i]) > quatEps {
			t.Fatalf("zero ranges produced %v, want identity %v", constrained, Ident)
		}
	}

	// Twist-only range zero, swing still allowed: pure twist input -> identity.
	twistInput := FromZAxisAngle(0.9)
	_, twist, constrained, err := SwingTwist(&twistInput, &axis, fmath.Pi/2, 0, 0)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if fmath.Abs(twistAngleOf(&twist, &axis)) > angleEps {
		t.Errorf("zero twist range produced twist angle %v", twistAngleOf(&twist, &axis))
	}
	if !sameRotation(&constrained, &Ident) {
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
	nanAxis := vec3.T{nan32(), 0, 0}
	if _, _, _, err := SwingTwist(&valid, &nanAxis, 1, -1, 1); err != ErrNonFiniteInput {
		t.Errorf("NaN axis: got %v, want ErrNonFiniteInput", err)
	}
	infAxis := vec3.T{inf32(), 0, 0}
	if _, _, _, err := SwingTwist(&valid, &infAxis, 1, -1, 1); err != ErrNonFiniteInput {
		t.Errorf("Inf axis: got %v, want ErrNonFiniteInput", err)
	}

	// Zero and non-finite quaternion.
	if _, _, _, err := SwingTwist(&Zero, &axis, 1, -1, 1); err != ErrInvalidQuaternion {
		t.Errorf("zero quaternion: got %v, want ErrInvalidQuaternion", err)
	}
	nanQuat := T{nan32(), 0, 0, 1}
	if _, _, _, err := SwingTwist(&nanQuat, &axis, 1, -1, 1); err != ErrNonFiniteInput {
		t.Errorf("NaN quaternion: got %v, want ErrNonFiniteInput", err)
	}
	infQuat := T{0, 0, 0, -inf32()}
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
	if _, _, _, err := SwingTwist(&valid, &axis, nan32(), -1, 1); err != ErrNonFiniteInput {
		t.Errorf("NaN swing angle: got %v, want ErrNonFiniteInput", err)
	}
	if _, _, _, err := SwingTwist(&valid, &axis, 1, inf32(), 1); err != ErrNonFiniteInput {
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

	swing, twist, constrained, err := SwingTwist(&nonUnit, &axis, fmath.Pi, -fmath.Pi, fmath.Pi)
	if err != nil {
		t.Fatalf("SwingTwist returned error: %v", err)
	}
	if !swing.IsUnitQuat(quatEps) || !twist.IsUnitQuat(quatEps) || !constrained.IsUnitQuat(quatEps) {
		t.Fatalf("non-unit input did not yield unit output: %v %v %v", swing, twist, constrained)
	}
	unitInput := FromZAxisAngle(0.6)
	if !sameRotation(&constrained, &unitInput) {
		t.Errorf("normalized input mismatch: got %v, want %v", constrained, unitInput)
	}
}
