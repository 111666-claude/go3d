package hermit

import (
	"math"
	"testing"

	"github.com/ungerik/go3d/float64/vec3"
)

const tol64 = 1e-10

func assertOrthonormal64(t *testing.T, frames []Frame, label string) {
	t.Helper()
	for i, f := range frames {
		if math.Abs(f.Tangent.LengthSqr()-1) > tol64 {
			t.Errorf("%s frame %d: tangent not unit: len²=%g", label, i, f.Tangent.LengthSqr())
		}
		if math.Abs(f.Normal.LengthSqr()-1) > tol64 {
			t.Errorf("%s frame %d: normal not unit: len²=%g", label, i, f.Normal.LengthSqr())
		}
		if math.Abs(f.Binormal.LengthSqr()-1) > tol64 {
			t.Errorf("%s frame %d: binormal not unit: len²=%g", label, i, f.Binormal.LengthSqr())
		}
		if d := vec3.Dot(&f.Tangent, &f.Normal); math.Abs(d) > tol64 {
			t.Errorf("%s frame %d: tangent·normal = %g", label, i, d)
		}
		if d := vec3.Dot(&f.Tangent, &f.Binormal); math.Abs(d) > tol64 {
			t.Errorf("%s frame %d: tangent·binormal = %g", label, i, d)
		}
		if d := vec3.Dot(&f.Normal, &f.Binormal); math.Abs(d) > tol64 {
			t.Errorf("%s frame %d: normal·binormal = %g", label, i, d)
		}
		cross := vec3.Cross(&f.Tangent, &f.Normal)
		if !cross.PracticallyEquals(&f.Binormal, tol64) {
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
	params := []float64{0, 0.25, 0.5, 0.75, 1}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	if len(frames) != len(params) {
		t.Fatalf("got %d frames, want %d", len(frames), len(params))
	}
	assertOrthonormal64(t, frames, "straight")

	for i, f := range frames {
		if !f.Tangent.PracticallyEquals(&vec3.UnitX, tol64) {
			t.Errorf("frame %d tangent = %v, want +X", i, f.Tangent)
		}
		if !f.Normal.PracticallyEquals(&vec3.UnitY, tol64) {
			t.Errorf("frame %d normal = %v, want +Y", i, f.Normal)
		}
		if !f.Binormal.PracticallyEquals(&vec3.UnitZ, tol64) {
			t.Errorf("frame %d binormal = %v, want +Z", i, f.Binormal)
		}
		wantPoint := vec3.T{2 * params[i], 0, 0}
		if !f.Point.PracticallyEquals(&wantPoint, tol64) {
			t.Errorf("frame %d point = %v, want %v", i, f.Point, wantPoint)
		}
	}
}

// TestFramesSChain crosses an inflection point where a Frenet frame flips;
// the rotation minimizing frame stays continuous.
func TestFramesSChain(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{1, 0, 0}},
		B: PointTangent{Point: vec3.T{2, 0, 0}, Tangent: vec3.T{1, -4, 0}},
	}
	up := vec3.UnitY
	params := []float64{0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	assertOrthonormal64(t, frames, "schain")

	for i, f := range frames {
		if f.Binormal[2] <= 0 {
			t.Errorf("frame %d binormal Z = %g, must stay positive across inflection", i, f.Binormal[2])
		}
		if math.Abs(f.Binormal[0]) > tol64 || math.Abs(f.Binormal[1]) > tol64 {
			t.Errorf("frame %d binormal = %v, want (0,0,+1)-ish", i, f.Binormal)
		}
		rawT := herm.Tangent(params[i])
		wantT := rawT.Normalized()
		if !f.Tangent.PracticallyEquals(&wantT, tol64) {
			t.Errorf("frame %d tangent = %v, want %v", i, f.Tangent, wantT)
		}
		wantP := herm.Point(params[i])
		if !f.Point.PracticallyEquals(&wantP, tol64) {
			t.Errorf("frame %d point = %v, want %v", i, f.Point, wantP)
		}
	}

	for i := 1; i < len(frames); i++ {
		if d := vec3.Dot(&frames[i-1].Normal, &frames[i].Normal); d < 0 {
			t.Errorf("normal flipped between frame %d and %d (dot=%g)", i-1, i, d)
		}
	}

	// The Frenet binormal (T × T') flips sign across the inflection.
	var frenetSigns []float64
	for _, p := range []float64{0.3, 0.7} {
		tan := herm.Tangent(p)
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
	if math.Copysign(1, frenetSigns[0]) == math.Copysign(1, frenetSigns[1]) {
		t.Fatalf("test setup error: Frenet binormals should flip, got %v", frenetSigns)
	}
}

// TestFramesUpParallelToTangent uses an up vector parallel (and then zero)
// to the first tangent: a deterministic fallback axis must be chosen.
func TestFramesUpParallelToTangent(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{2, 0, 0}},
		B: PointTangent{Point: vec3.T{2, 0, 0}, Tangent: vec3.T{2, 0, 0}},
	}
	params := []float64{0, 0.5, 1}

	for _, up := range []vec3.T{{1, 0, 0}, {-3, 0, 0}, {0, 0, 0}} {
		frames, err := herm.Frames(&up, params)
		if err != nil {
			t.Fatalf("up=%v: %v", up, err)
		}
		assertOrthonormal64(t, frames, "parallel-up")
		for i, f := range frames {
			if math.Abs(f.Normal[0]) > tol64 {
				t.Errorf("up=%v frame %d normal X = %g, want 0", up, i, f.Normal[0])
			}
		}
	}
}

// TestFramesNearZeroTangent builds a curve whose tangents collapse and
// checks the frame stays finite, orthonormal and continuous.
func TestFramesNearZeroTangent(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{0, 0, 0}},
		B: PointTangent{Point: vec3.T{1, 1, 0}, Tangent: vec3.T{0, 0, 0}},
	}
	params := []float64{0, 0.25, 0.5, 0.75, 1}
	up := vec3.UnitY

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	for i, f := range frames {
		for _, v := range [3]vec3.T{f.Tangent, f.Normal, f.Binormal} {
			for _, c := range v {
				if math.IsNaN(c) || math.IsInf(c, 0) {
					t.Fatalf("frame %d contains non-finite component %v", i, v)
				}
			}
		}
	}
	assertOrthonormal64(t, frames, "zero-tangent")
	for i := 1; i < len(frames); i++ {
		if d := vec3.Dot(&frames[i-1].Normal, &frames[i].Normal); d < -tol64 {
			t.Errorf("normal flipped around zero tangent at frame %d (dot=%g)", i, d)
		}
	}
}

// TestFramesVeryCloseParams places two parameters extremely close together.
func TestFramesVeryCloseParams(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{1, 0, 0}},
		B: PointTangent{Point: vec3.T{2, 0, 0}, Tangent: vec3.T{1, -4, 0}},
	}
	up := vec3.UnitY
	params := []float64{0, 0.5, 0.5 + 1e-12, 1}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	assertOrthonormal64(t, frames, "close-params")
	if d := vec3.Dot(&frames[1].Normal, &frames[2].Normal); d < 1-tol64 {
		t.Errorf("near-identical samples changed orientation: dot=%g", d)
	}
}

// TestFramesErrors covers the deterministic failure cases.
func TestFramesErrors(t *testing.T) {
	good := vec3.T{1, 0, 0}
	up := vec3.UnitY
	goodParams := []float64{0, 0.5, 1}

	if _, err := Frames(&good, &good, &good, &good, &up, nil); err == nil {
		t.Error("empty params: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float64{0.5, 0.5, 1}); err == nil {
		t.Error("duplicate params: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float64{0.5, 0.4, 1}); err == nil {
		t.Error("decreasing params: expected error")
	}
	nan := vec3.T{math.NaN(), 0, 0}
	if _, err := Frames(&nan, &good, &good, &good, &up, goodParams); err == nil {
		t.Error("NaN control point: expected error")
	}
	inf := vec3.T{math.Inf(1), 0, 0}
	if _, err := Frames(&good, &good, &inf, &good, &up, goodParams); err == nil {
		t.Error("Inf control point: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float64{0, math.NaN(), 1}); err == nil {
		t.Error("NaN parameter: expected error")
	}
	if _, err := Frames(&good, &good, &good, &good, &up, []float64{0, math.Inf(1), 1}); err == nil {
		t.Error("Inf parameter: expected error")
	}
	badUp := vec3.T{math.NaN(), 0, 0}
	if _, err := Frames(&good, &good, &good, &good, &badUp, goodParams); err == nil {
		t.Error("NaN up vector: expected error")
	}
}

// TestFramesGeneral3D sweeps a non-planar curve.
func TestFramesGeneral3D(t *testing.T) {
	herm := T{
		A: PointTangent{Point: vec3.T{0, 0, 0}, Tangent: vec3.T{1, 0, 1}},
		B: PointTangent{Point: vec3.T{2, 1, 1}, Tangent: vec3.T{0, -1, 1}},
	}
	up := vec3.T{0, 0, 1}
	params := make([]float64, 41)
	for i := range params {
		params[i] = float64(i) / 40
	}

	frames, err := herm.Frames(&up, params)
	if err != nil {
		t.Fatal(err)
	}
	assertOrthonormal64(t, frames, "3d")
	for i := 1; i < len(frames); i++ {
		if d := vec3.Dot(&frames[i-1].Normal, &frames[i].Normal); d < 0 {
			t.Errorf("normal flipped at frame %d (dot=%g)", i, d)
		}
		if d := vec3.Dot(&frames[i-1].Binormal, &frames[i].Binormal); d < 0 {
			t.Errorf("binormal flipped at frame %d (dot=%g)", i, d)
		}
	}
}
