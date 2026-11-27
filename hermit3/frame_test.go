package hermit

import (
	"math"
	"testing"

	mathf "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
)

const tol = 1e-5

func assertOrthonormal(t *testing.T, frames []Frame, label string) {
	t.Helper()
	for i, f := range frames {
		if mathf.Abs(f.Tangent.LengthSqr()-1) > tol {
			t.Errorf("%s frame %d: tangent not unit: %v (len²=%g)", label, i, f.Tangent, f.Tangent.LengthSqr())
		}
		if mathf.Abs(f.Normal.LengthSqr()-1) > tol {
			t.Errorf("%s frame %d: normal not unit: %v (len²=%g)", label, i, f.Normal, f.Normal.LengthSqr())
		}
		if mathf.Abs(f.Binormal.LengthSqr()-1) > tol {
			t.Errorf("%s frame %d: binormal not unit: %v (len²=%g)", label, i, f.Binormal, f.Binormal.LengthSqr())
		}
		if d := vec3.Dot(&f.Tangent, &f.Normal); mathf.Abs(d) > tol {
			t.Errorf("%s frame %d: tangent·normal = %g", label, i, d)
		}
		if d := vec3.Dot(&f.Tangent, &f.Binormal); mathf.Abs(d) > tol {
			t.Errorf("%s frame %d: tangent·binormal = %g", label, i, d)
		}
		if d := vec3.Dot(&f.Normal, &f.Binormal); mathf.Abs(d) > tol {
			t.Errorf("%s frame %d: normal·binormal = %g", label, i, d)
		}
		// Right handed: Tangent × Normal == Binormal
		cross := vec3.Cross(&f.Tangent, &f.Normal)
		if !cross.PracticallyEquals(&f.Binormal, tol) {
			t.Errorf("%s frame %d: not right handed, T×N=%v want %v", label, i, cross, f.Binormal)
		}
	}
}

// TestFramesStraightLine walks from (0,0,0) to (2,0,0) along the X axis
// with up +Y: every tangent must be +X and every normal must stay +Y.
func TestFramesStraightLine(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{2, 0, 0}},
		B: PointTangent{Point: vec3.T{2, 0, 0}, Tangent: vec3.T{2, 0, 0}},
	}
	up := vec3.UnitY
	params := []float32{0, 0.25, 0.5, 0.75, 1}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	if len(frames) != len(params) {
		t.Fatalf("got %d frames, want %d", len(frames), len(params))
	}
	assertOrthonormal(t, frames, "straight")

	for i, f := range frames {
		if !f.Tangent.PracticallyEquals(&vec3.UnitX, tol) {
			t.Errorf("frame %d tangent = %v, want +X", i, f.Tangent)
		}
		if !f.Normal.PracticallyEquals(&vec3.UnitY, tol) {
			t.Errorf("frame %d normal = %v, want +Y", i, f.Normal)
		}
		if !f.Binormal.PracticallyEquals(&vec3.UnitZ, tol) {
			t.Errorf("frame %d binormal = %v, want +Z", i, f.Binormal)
		}
		wantPoint := vec3.T{2 * params[i], 0, 0}
		if !f.Point.PracticallyEquals(&wantPoint, tol) {
			t.Errorf("frame %d point = %v, want %v", i, f.Point, wantPoint)
		}
	}
}

// TestFramesSChain crosses an inflection point: the planar S curve bends
// one way then the other, where a Frenet normal/binormal flips sign.
// The transported frame must stay continuous instead.
func TestFramesSChain(t *testing.T) {
	// Planar XY curve starting along +X with up +Y. The opposing end
	// tangent makes the turning direction reverse at an interior point,
	// so the Frenet binormal switches from +Z to -Z there.
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{1, 0, 0}},
		B: PointTangent{Point: vec3.T{2, 0, 0}, Tangent: vec3.T{1, -4, 0}},
	}
	up := vec3.UnitY
	params := []float32{0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	assertOrthonormal(t, frames, "schain")

	for i, f := range frames {
		// Curve stays in the XY plane, so a continuous frame keeps its
		// binormal on +Z (a Frenet frame would switch it to -Z).
		if f.Binormal[2] <= 0 {
			t.Errorf("frame %d binormal Z = %g, must stay positive across inflection", i, f.Binormal[2])
		}
		if mathf.Abs(f.Binormal[0]) > tol || mathf.Abs(f.Binormal[1]) > tol {
			t.Errorf("frame %d binormal = %v, want (0,0,+1)-ish", i, f.Binormal)
		}
		// Reported tangent must match the spline Tangent() interface.
		rawT := herm.Tangent(params[i])
		wantT := rawT.Normalized()
		if !f.Tangent.PracticallyEquals(&wantT, tol) {
			t.Errorf("frame %d tangent = %v, want %v", i, f.Tangent, wantT)
		}
		wantP := herm.Point(params[i])
		if !f.Point.PracticallyEquals(&wantP, tol) {
			t.Errorf("frame %d point = %v, want %v", i, f.Point, wantP)
		}
	}

	// Consecutive normals vary smoothly: no sudden 180 degree flip.
	for i := 1; i < len(frames); i++ {
		if d := vec3.Dot(&frames[i-1].Normal, &frames[i].Normal); d < 0 {
			t.Errorf("normal flipped between frame %d and %d (dot=%g)", i-1, i, d)
		}
	}

	// Demonstrate the Frenet failure this fixes: on either side of the
	// inflection, Frenet binormals (T × T', Z component) flip sign.
	var frenetSigns []float32
	for _, p := range []float32{0.3, 0.7} {
		tan := herm.Tangent(p)
		// Second derivative of the Hermite spline at p.
		h00 := 12*p*p - 12*p
		h10 := 6*p*p - 8*p + 2
		h01 := -h00
		h11 := 6*p*p - 4*p
		second := herm.A.Point.Scaled(h00)
		v := herm.A.Tangent.Scaled(h10)
		second.Add(&v)
		v = herm.B.Point.Scaled(h01)
		second.Add(&v)
		v = herm.B.Tangent.Scaled(h11)
		second.Add(&v)
		frenet := vec3.Cross(&tan, &second)
		frenetSigns = append(frenetSigns, frenet[2])
	}
	if frenetSigns[0] == 0 || sign(frenetSigns[0]) == sign(frenetSigns[1]) {
		t.Fatalf("test setup error: Frenet binormals should flip, got %v", frenetSigns)
	}
}

func sign(x float32) int {
	if x > 0 {
		return 1
	}
	return -1
}

// TestFramesUpParallelToTangent uses an up vector parallel (and then zero)
// to the first tangent: a deterministic fallback axis must be chosen.
func TestFramesUpParallelToTangent(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{2, 0, 0}},
		B: PointTangent{Point: vec3.T{2, 0, 0}, Tangent: vec3.T{2, 0, 0}},
	}
	params := []float32{0, 0.5, 1}

	for _, up := range []vec3.T{{1, 0, 0}, {-3, 0, 0}, {0, 0, 0}} {
		frames, err := herm.Frames(&up, params)
		if err != nil {
			t.Fatalf("up=%v: %v", up, err)
		}
		assertOrthonormal(t, frames, "parallel-up")
		// Tangent is X, least-aligned deterministic axes are Y or Z;
		// either way the normal must have no X component.
		for i, f := range frames {
			if mathf.Abs(f.Normal[0]) > tol {
				t.Errorf("up=%v frame %d normal X = %g, want 0", up, i, f.Normal[0])
			}
		}
	}
}

// TestFramesNearZeroTangent builds a curve with a cusp-like zero tangent
// at an interior sample and checks the frame stays finite and continuous.
func TestFramesNearZeroTangent(t *testing.T) {
	// Tangents chosen so the interior tangent magnitude collapses.
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{0, 0, 0}},
		B: PointTangent{Point: vec3.T{1, 1, 0}, Tangent: vec3.T{0, 0, 0}},
	}
	params := []float32{0, 0.25, 0.5, 0.75, 1}
	up := vec3.UnitY

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	for i, f := range frames {
		for _, v := range [3]vec3.T{f.Tangent, f.Normal, f.Binormal} {
			for _, c := range v {
				if math.IsNaN(float64(c)) || math.IsInf(float64(c), 0) {
					t.Fatalf("frame %d contains non-finite component %v", i, v)
				}
			}
		}
	}
	assertOrthonormal(t, frames, "zero-tangent")
	for i := 1; i < len(frames); i++ {
		if d := vec3.Dot(&frames[i-1].Normal, &frames[i].Normal); d < -tol {
			t.Errorf("normal flipped around zero tangent at frame %d (dot=%g)", i, d)
		}
	}
}

// TestFramesVeryCloseParams places two parameters extremely close together:
// the step must reuse the previous orientation instead of dividing by a
// near-zero chord length.
func TestFramesVeryCloseParams(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{1, 2, 0}},
		B: PointTangent{Point: vec3.T{2, 0, 0}, Tangent: vec3.T{1, -2, 0}},
	}
	up := vec3.UnitY
	params := []float32{0, 0.5, 0.5 + 1e-7, 1}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	assertOrthonormal(t, frames, "close-params")
	if d := vec3.Dot(&frames[1].Normal, &frames[2].Normal); d < 1-tol {
		t.Errorf("near-identical samples changed orientation: dot=%g", d)
	}
}

// TestFramesErrors covers the deterministic failure cases.
func TestFramesErrors(t *testing.T) {
	good := vec3.T{1, 0, 0}
	up := vec3.UnitY
	goodParams := []float32{0, 0.5, 1}

	if _, err := Frames(&good, &good, &good, &good, &up, nil); err == nil {
		t.Error("empty params: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float32{0.5, 0.5, 1}); err == nil {
		t.Error("duplicate params: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float32{0.5, 0.4, 1}); err == nil {
		t.Error("decreasing params: expected error")
	}
	nan := vec3.T{float32(math.NaN()), 0, 0}
	if _, err := Frames(&nan, &good, &good, &good, &up, goodParams); err == nil {
		t.Error("NaN control point: expected error")
	}
	inf := vec3.T{float32(math.Inf(1)), 0, 0}
	if _, err := Frames(&good, &good, &inf, &good, &up, goodParams); err == nil {
		t.Error("Inf control point: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float32{0, float32(math.NaN()), 1}); err == nil {
		t.Error("NaN parameter: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float32{0, float32(math.Inf(1)), 1}); err == nil {
		t.Error("Inf parameter: expected error")
	}
	badUp := vec3.T{float32(math.NaN()), 0, 0}
	if _, err := Frames(&good, &good, &good, &good, &badUp, goodParams); err == nil {
		t.Error("NaN up vector: expected error")
	}
}

// TestFramesGeneral3D sweeps a non-planar curve and checks every frame is
// orthonormal, right handed and smoothly transported.
func TestFramesGeneral3D(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{1, 0, 1}},
		B: PointTangent{Point: vec3.T{2, 1, 1}, Tangent: vec3.T{0, -1, 1}},
	}
	up := vec3.T{0, 0, 1}
	params := make([]float32, 41)
	for i := range params {
		params[i] = float32(i) / 40
	}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	assertOrthonormal(t, frames, "3d")
	for i := 1; i < len(frames); i++ {
		if d := vec3.Dot(&frames[i-1].Normal, &frames[i].Normal); d < 0 {
			t.Errorf("normal flipped at frame %d (dot=%g)", i, d)
		}
		if d := vec3.Dot(&frames[i-1].Binormal, &frames[i].Binormal); d < 0 {
			t.Errorf("binormal flipped at frame %d (dot=%g)", i, d)
		}
	}
}
