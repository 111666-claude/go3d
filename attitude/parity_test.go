package attitude_test

import (
	"math"
	"testing"

	attitude32 "github.com/ungerik/go3d/attitude"
	attitude64 "github.com/ungerik/go3d/float64/attitude"
	quaternion64 "github.com/ungerik/go3d/float64/quaternion"
	vec364 "github.com/ungerik/go3d/float64/vec3"
	quaternion32 "github.com/ungerik/go3d/quaternion"
	vec332 "github.com/ungerik/go3d/vec3"
)

// TestFloat32AndFloat64Agree builds the same trajectory in both precisions and
// compares the returned orientations including their sign. The two packages
// promise the same semantics, so any divergence shows up here.
func TestFloat32AndFloat64Agree(t *testing.T) {
	axis32 := vec332.T{1, 2, -1}
	axis64 := vec364.T{1, 2, -1}
	initial32 := quaternion32.FromAxisAngle(&axis32, 0.9)
	initial64 := quaternion64.FromAxisAngle(&axis64, 0.9)

	intervals32 := []attitude32.Interval{
		{Start: 0, End: 0.5, AngularVelocity: vec332.T{0, 0, math.Pi}},
		{Start: 0.5, End: 1.25, AngularVelocity: vec332.T{0.4, -1.2, 0.8}},
		{Start: 1.25, End: 2, AngularVelocity: vec332.T{0.4, -1.2, 0.8}},
	}
	intervals64 := make([]attitude64.Interval, len(intervals32))
	for i, iv := range intervals32 {
		intervals64[i] = attitude64.Interval{
			Start: float64(iv.Start),
			End:   float64(iv.End),
			AngularVelocity: vec364.T{
				float64(iv.AngularVelocity[0]),
				float64(iv.AngularVelocity[1]),
				float64(iv.AngularVelocity[2]),
			},
		}
	}

	traj32, err := attitude32.FromIntervals(&initial32, intervals32)
	if err != nil {
		t.Fatalf("float32 FromIntervals: %v", err)
	}
	traj64, err := attitude64.FromIntervals(&initial64, intervals64)
	if err != nil {
		t.Fatalf("float64 FromIntervals: %v", err)
	}

	for _, at := range []float64{-1, 0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2, 10} {
		q32 := traj32.At(float32(at))
		q64 := traj64.At(at)

		if !q32.IsUnitQuat(1e-5) {
			t.Fatalf("float32 At(%v) is not unit: %v (norm %v)", at, q32, q32.Norm())
		}
		if math.Abs(q64.Norm()-1) > 1e-12 {
			t.Fatalf("float64 At(%v) is not unit: %v (norm %v)", at, q64, q64.Norm())
		}

		// q and -q describe the same attitude, and canonicalization makes both
		// precisions choose the same sign for the continuous path.
		for i := 0; i < 4; i++ {
			if math.Abs(float64(q32[i])-q64[i]) > 1e-5 {
				t.Fatalf("At(%v): float32 %v and float64 %v differ at component %d", at, q32, q64, i)
			}
		}
	}

	if math.Abs(float64(traj32.Start())-traj64.Start()) > 1e-6 ||
		math.Abs(float64(traj32.End())-traj64.End()) > 1e-6 ||
		traj32.NumIntervals() != traj64.NumIntervals() {
		t.Fatalf("span mismatch: float32 [%v, %v) %d intervals, float64 [%v, %v) %d intervals",
			traj32.Start(), traj32.End(), traj32.NumIntervals(),
			traj64.Start(), traj64.End(), traj64.NumIntervals())
	}
}

// TestRotationOrderMattersInBothPrecisions is the reference ordering check for
// both precisions: X then Z must differ from Z then X, and each must match the
// corresponding quaternion product.
func TestRotationOrderMattersInBothPrecisions(t *testing.T) {
	qx32 := quaternion32.FromXAxisAngle(0.5)
	qz32 := quaternion32.FromZAxisAngle(0.5)
	first32, err := attitude32.FromSamples(&quaternion32.Ident, []attitude32.Sample{
		{Time: 0, AngularVelocity: vec332.T{1, 0, 0}},
		{Time: 0.5, AngularVelocity: vec332.T{0, 0, 1}},
		{Time: 1, AngularVelocity: vec332.Zero},
	})
	if err != nil {
		t.Fatalf("float32 FromSamples: %v", err)
	}
	reversed32, err := attitude32.FromSamples(&quaternion32.Ident, []attitude32.Sample{
		{Time: 0, AngularVelocity: vec332.T{0, 0, 1}},
		{Time: 0.5, AngularVelocity: vec332.T{1, 0, 0}},
		{Time: 1, AngularVelocity: vec332.Zero},
	})
	if err != nil {
		t.Fatalf("float32 FromSamples: %v", err)
	}
	want32 := quaternion32.Mul(&qx32, &qz32)
	if !quatSignEqual32(t, first32.At(1), want32) {
		t.Fatalf("float32 X then Z = %v, want qX*qZ = %v", first32.At(1), want32)
	}
	wantReversed32 := quaternion32.Mul(&qz32, &qx32)
	if !quatSignEqual32(t, reversed32.At(1), wantReversed32) {
		t.Fatalf("float32 Z then X = %v, want qZ*qX = %v", reversed32.At(1), wantReversed32)
	}
	if quatSignEqual32(t, first32.At(1), reversed32.At(1)) {
		t.Fatalf("float32 X then Z and Z then X produced the same attitude")
	}

	qx64 := quaternion64.FromXAxisAngle(0.5)
	qz64 := quaternion64.FromZAxisAngle(0.5)
	first64, err := attitude64.FromSamples(&quaternion64.Ident, []attitude64.Sample{
		{Time: 0, AngularVelocity: vec364.T{1, 0, 0}},
		{Time: 0.5, AngularVelocity: vec364.T{0, 0, 1}},
		{Time: 1, AngularVelocity: vec364.Zero},
	})
	if err != nil {
		t.Fatalf("float64 FromSamples: %v", err)
	}
	reversed64, err := attitude64.FromSamples(&quaternion64.Ident, []attitude64.Sample{
		{Time: 0, AngularVelocity: vec364.T{0, 0, 1}},
		{Time: 0.5, AngularVelocity: vec364.T{1, 0, 0}},
		{Time: 1, AngularVelocity: vec364.Zero},
	})
	if err != nil {
		t.Fatalf("float64 FromSamples: %v", err)
	}
	want64 := quaternion64.Mul(&qx64, &qz64)
	if !quatSignEqual64(t, first64.At(1), want64) {
		t.Fatalf("float64 X then Z = %v, want qX*qZ = %v", first64.At(1), want64)
	}
	wantReversed64 := quaternion64.Mul(&qz64, &qx64)
	if !quatSignEqual64(t, reversed64.At(1), wantReversed64) {
		t.Fatalf("float64 Z then X = %v, want qZ*qX = %v", reversed64.At(1), wantReversed64)
	}
	if quatSignEqual64(t, first64.At(1), reversed64.At(1)) {
		t.Fatalf("float64 X then Z and Z then X produced the same attitude")
	}
}

// TestZQuarterTurnInBothPrecisions checks the reference X-to-Y scenario with
// both precisions.
func TestZQuarterTurnInBothPrecisions(t *testing.T) {
	traj32, err := attitude32.FromIntervals(&quaternion32.Ident, []attitude32.Interval{
		{Start: 0, End: 0.5, AngularVelocity: vec332.T{0, 0, math.Pi}},
	})
	if err != nil {
		t.Fatalf("float32 FromIntervals: %v", err)
	}
	traj64, err := attitude64.FromIntervals(&quaternion64.Ident, []attitude64.Interval{
		{Start: 0, End: 0.5, AngularVelocity: vec364.T{0, 0, math.Pi}},
	})
	if err != nil {
		t.Fatalf("float64 FromIntervals: %v", err)
	}

	q32 := traj32.At(0.5)
	x32 := q32.RotatedVec3(&vec332.UnitX)
	if math.Abs(float64(x32[0])) > 1e-6 ||
		math.Abs(float64(x32[1]-1)) > 1e-6 ||
		math.Abs(float64(x32[2])) > 1e-6 {
		t.Fatalf("float32 X axis rotated to %v, want Y axis", x32)
	}

	q64 := traj64.At(0.5)
	x64 := q64.RotatedVec3(&vec364.UnitX)
	if math.Abs(x64[0]) > 1e-12 ||
		math.Abs(x64[1]-1) > 1e-12 ||
		math.Abs(x64[2]) > 1e-12 {
		t.Fatalf("float64 X axis rotated to %v, want Y axis", x64)
	}
}

func quatSignEqual32(t *testing.T, a, b quaternion32.T) bool {
	t.Helper()
	same := true
	negated := true
	for i := 0; i < 4; i++ {
		if math.Abs(float64(a[i]-b[i])) > 1e-5 {
			same = false
		}
		if math.Abs(float64(a[i]+b[i])) > 1e-5 {
			negated = false
		}
	}
	return same || negated
}

func quatSignEqual64(t *testing.T, a, b quaternion64.T) bool {
	t.Helper()
	same := true
	negated := true
	for i := 0; i < 4; i++ {
		if math.Abs(a[i]-b[i]) > 1e-12 {
			same = false
		}
		if math.Abs(a[i]+b[i]) > 1e-12 {
			negated = false
		}
	}
	return same || negated
}
