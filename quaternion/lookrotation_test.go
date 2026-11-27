package quaternion

import (
	stdmath "math"
	"testing"

	"github.com/ungerik/go3d/vec3"
)

const lookRotationTestTolerance = 1e-5

func lookRotationAbs32(f float32) float32 {
	if f < 0 {
		return -f
	}
	return f
}

// lookRotationQuatEquals compares two quaternions component wise. Unlike the
// vector and matrix types, quaternion.T has no PracticallyEquals method.
func lookRotationQuatEquals(a, b *T, tolerance float32) bool {
	return stdmath.Abs(float64(a[0]-b[0])) <= float64(tolerance) &&
		stdmath.Abs(float64(a[1]-b[1])) <= float64(tolerance) &&
		stdmath.Abs(float64(a[2]-b[2])) <= float64(tolerance) &&
		stdmath.Abs(float64(a[3]-b[3])) <= float64(tolerance)
}

func TestLookRotationIdentity(t *testing.T) {
	// Local -Z is forward and local +Y is up. Looking along -Z with +Y up is
	// therefore the identity orientation.
	identity, basis, err := LookRotation(&vec3.T{0, 0, -1}, &vec3.T{0, 1, 0})
	if err != nil {
		t.Fatalf("LookRotation(forward=-Z, up=+Y) returned error: %v", err)
	}
	if !lookRotationQuatEquals(&identity, &Ident, lookRotationTestTolerance) {
		t.Errorf("LookRotation(forward=-Z, up=+Y) = %v, want ident %v", identity, Ident)
	}
	want := Basis{Right: vec3.UnitX, Up: vec3.UnitY, Forward: vec3.T{0, 0, -1}}
	if !basisLookRotationEquals(&basis, &want, lookRotationTestTolerance) {
		t.Errorf("LookRotation(forward=-Z, up=+Y) basis = %v, want %v", basis, want)
	}
}

func TestLookRotationForwardX(t *testing.T) {
	// Turning to face +X is a -90 degree rotation around the Y axis, which
	// leaves the up direction unchanged.
	localForward := vec3.T{0, 0, -1}
	quat, basis, err := LookRotation(&vec3.T{1, 0, 0}, &vec3.UnitY)
	if err != nil {
		t.Fatalf("LookRotation(forward=+X, up=+Y) returned error: %v", err)
	}

	rotated := quat.RotatedVec3(&localForward)
	if !rotated.PracticallyEquals(&vec3.UnitX, lookRotationTestTolerance) {
		t.Errorf("rotated local -Z = %v, want +X", rotated)
	}
	rotatedUp := quat.RotatedVec3(&vec3.UnitY)
	if !rotatedUp.PracticallyEquals(&vec3.UnitY, lookRotationTestTolerance) {
		t.Errorf("rotated local +Y = %v, want +Y", rotatedUp)
	}

	if !basis.Forward.PracticallyEquals(&vec3.UnitX, lookRotationTestTolerance) {
		t.Errorf("basis Forward = %v, want +X", basis.Forward)
	}
	checkLookRotationFrame(t, &quat, &basis)
}

func TestLookRotationBasisMatchesQuaternion(t *testing.T) {
	// For a variety of forward/up inputs, rotating the local axes with the
	// returned quaternion must reproduce the returned basis columns.
	forwards := []vec3.T{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{-1, 0, 0},
		{1, 1, 1},
		{0.3, -0.7, 0.2},
	}
	ups := []vec3.T{
		{0, 1, 0},
		{1, 1, 0},
		{0, 0, 1},
		{0.2, 1, 0.4},
	}
	for _, f := range forwards {
		for _, u := range ups {
			q, b, err := LookRotation(&f, &u)
			if err != nil {
				t.Fatalf("LookRotation(%v, %v) returned error: %v", f, u, err)
			}
			localX := vec3.UnitX
			localY := vec3.UnitY
			localNegZ := vec3.T{0, 0, -1}
			if got := q.RotatedVec3(&localX); !got.PracticallyEquals(&b.Right, lookRotationTestTolerance) {
				t.Errorf("LookRotation(%v, %v): rotated +X = %v, basis Right = %v", f, u, got, b.Right)
			}
			if got := q.RotatedVec3(&localY); !got.PracticallyEquals(&b.Up, lookRotationTestTolerance) {
				t.Errorf("LookRotation(%v, %v): rotated +Y = %v, basis Up = %v", f, u, got, b.Up)
			}
			if got := q.RotatedVec3(&localNegZ); !got.PracticallyEquals(&b.Forward, lookRotationTestTolerance) {
				t.Errorf("LookRotation(%v, %v): rotated -Z = %v, basis Forward = %v", f, u, got, b.Forward)
			}
			checkLookRotationFrame(t, &q, &b)
		}
	}
}

func TestLookRotationOrthogonalizesUp(t *testing.T) {
	// A reference up that leans along forward keeps only its sideways part.
	// up=(1,1,1) with forward=(0,0,-1) orthogonalizes to (1,1,0), so both inputs
	// must produce the same frame.
	quat, basis, err := LookRotation(&vec3.T{0, 0, -1}, &vec3.T{1, 1, 1})
	if err != nil {
		t.Fatalf("LookRotation with non-orthogonal up returned error: %v", err)
	}
	if lookRotationAbs32(vec3.Dot(&basis.Up, &basis.Forward)) > lookRotationTestTolerance {
		t.Errorf("basis Up %v is not orthogonal to Forward %v", basis.Up, basis.Forward)
	}

	// The same frame is obtained from the already orthogonalized up vector.
	orthogonalUp := vec3.T{1, 1, 0}
	quat2, basis2, err := LookRotation(&vec3.T{0, 0, -1}, &orthogonalUp)
	if err != nil {
		t.Fatalf("LookRotation with orthogonal up returned error: %v", err)
	}
	if !lookRotationQuatEquals(&quat, &quat2, lookRotationTestTolerance) {
		t.Errorf("quaternion with leaning up = %v, with orthogonalized up = %v", quat, quat2)
	}
	if !basisLookRotationEquals(&basis, &basis2, lookRotationTestTolerance) {
		t.Errorf("basis with leaning up = %v, with orthogonalized up = %v", basis, basis2)
	}
}

func TestLookRotationParallelUpFallsBack(t *testing.T) {
	// up parallel and near-parallel to forward must yield the same deterministic
	// fallback frame, not a NaN or a degenerate basis.
	exact, basisExact, err := LookRotation(&vec3.UnitY, &vec3.UnitY)
	if err != nil {
		t.Fatalf("LookRotation with parallel up returned error: %v", err)
	}
	near, basisNear, err := LookRotation(&vec3.UnitY, &vec3.T{1e-6, 1, 0})
	if err != nil {
		t.Fatalf("LookRotation with near-parallel up returned error: %v", err)
	}
	if !lookRotationQuatEquals(&exact, &near, lookRotationTestTolerance) {
		t.Errorf("parallel up quaternion = %v, near-parallel up quaternion = %v", exact, near)
	}
	if !basisLookRotationEquals(&basisExact, &basisNear, lookRotationTestTolerance) {
		t.Errorf("parallel up basis = %v, near-parallel up basis = %v", basisExact, basisNear)
	}

	// Facing +Y, the first fallback axis with |dot| < 0.9 is +Z, so the frame
	// is the -90 degree rotation around the X axis.
	wantForward := vec3.UnitY
	if !basisExact.Forward.PracticallyEquals(&wantForward, lookRotationTestTolerance) {
		t.Errorf("fallback Forward = %v, want +Y", basisExact.Forward)
	}
	wantUp := vec3.UnitZ
	if !basisExact.Up.PracticallyEquals(&wantUp, lookRotationTestTolerance) {
		t.Errorf("fallback Up = %v, want +Z", basisExact.Up)
	}
	rotatedForward := exact.RotatedVec3(&vec3.T{0, 0, -1})
	if !rotatedForward.PracticallyEquals(&vec3.UnitY, lookRotationTestTolerance) {
		t.Errorf("fallback rotation of local -Z is not +Y")
	}
	checkLookRotationFrame(t, &exact, &basisExact)
}

func TestLookRotationFallbacksStayRightHanded(t *testing.T) {
	// Every world axis direction, including the ones where up is parallel to
	// forward, must produce an orthonormal right-handed frame.
	directions := []vec3.T{
		{1, 0, 0},
		{-1, 0, 0},
		{0, 1, 0},
		{0, -1, 0},
		{0, 0, 1},
		{0, 0, -1},
		{1, 1, 0},
		{1, -1, 1},
		{-0.4, 0.9, 0.2},
	}
	for _, f := range directions {
		for _, upScale := range []float32{1, -1, 0.5} {
			up := vec3.T{f[0] * upScale, f[1] * upScale, f[2] * upScale}
			q, b, err := LookRotation(&f, &up)
			if err != nil {
				t.Fatalf("LookRotation(%v, %v) returned error: %v", f, up, err)
			}
			checkLookRotationFrame(t, &q, &b)
		}
	}
}

func TestLookRotationKeepsRequestedUp(t *testing.T) {
	// Facing +X, the upright reference is usable and must not trigger a fallback.
	q, b, err := LookRotation(&vec3.UnitX, &vec3.UnitY)
	if err != nil {
		t.Fatalf("LookRotation returned error: %v", err)
	}
	if !b.Up.PracticallyEquals(&vec3.UnitY, lookRotationTestTolerance) {
		t.Errorf("up should stay +Y for forward=+X, got %v", b.Up)
	}
	checkLookRotationFrame(t, &q, &b)
}

func TestLookRotationZeroUpUsesFallback(t *testing.T) {
	// up=(0,0,0) is unspecified. It must not fail, and must give the same
	// deterministic frame as an up that is parallel to forward.
	zeroUp, zeroUpBasis, err := LookRotation(&vec3.UnitX, &vec3.T{0, 0, 0})
	if err != nil {
		t.Fatalf("LookRotation with zero up returned error: %v", err)
	}
	parallel, parallelBasis, err := LookRotation(&vec3.UnitX, &vec3.UnitX)
	if err != nil {
		t.Fatalf("LookRotation with parallel up returned error: %v", err)
	}
	if !lookRotationQuatEquals(&zeroUp, &parallel, lookRotationTestTolerance) {
		t.Errorf("zero up quaternion = %v, parallel up quaternion = %v", zeroUp, parallel)
	}
	if !basisLookRotationEquals(&zeroUpBasis, &parallelBasis, lookRotationTestTolerance) {
		t.Errorf("zero up basis = %v, parallel up basis = %v", zeroUpBasis, parallelBasis)
	}
	// Facing +X, the fallback candidates are +Z (dot 0) and +Y (dot 0); the
	// first one in the list, +Z, is used.
	if !zeroUpBasis.Up.PracticallyEquals(&vec3.UnitZ, lookRotationTestTolerance) {
		t.Errorf("zero up fallback Up = %v, want +Z", zeroUpBasis.Up)
	}
	checkLookRotationFrame(t, &zeroUp, &zeroUpBasis)
}

func TestLookRotationErrors(t *testing.T) {
	nan := float32(stdmath.NaN())
	inf := float32(stdmath.Inf(1))

	cases := []struct {
		name    string
		forward vec3.T
		up      vec3.T
		want    error
	}{
		{"zero forward", vec3.T{0, 0, 0}, vec3.UnitY, ErrLookRotationZeroForward},
		{"NaN forward", vec3.T{nan, 0, -1}, vec3.UnitY, ErrLookRotationNonFinite},
		{"Inf forward", vec3.T{inf, 0, 0}, vec3.UnitY, ErrLookRotationNonFinite},
		{"NaN up", vec3.UnitX, vec3.T{0, nan, 1}, ErrLookRotationNonFinite},
		{"Inf up", vec3.UnitX, vec3.T{0, inf, 1}, ErrLookRotationNonFinite},
	}
	for _, c := range cases {
		q, b, err := LookRotation(&c.forward, &c.up)
		if err != c.want {
			t.Errorf("%s: LookRotation returned error %v, want %v", c.name, err, c.want)
			continue
		}
		if q != Zero {
			t.Errorf("%s: quaternion on error = %v, want Zero", c.name, q)
		}
		if b != (Basis{}) {
			t.Errorf("%s: basis on error = %v, want zero basis", c.name, b)
		}
	}
}

func TestLookRotationSignCanonical(t *testing.T) {
	// forward and a negated forward describe the same direction and must yield
	// the same canonical quaternion, as does scaling either input.
	quat, basis, err := LookRotation(&vec3.T{1, 0, 0}, &vec3.UnitY)
	if err != nil {
		t.Fatalf("LookRotation returned error: %v", err)
	}
	scaled, scaledBasis, err := LookRotation(&vec3.T{2e10, 0, 0}, &vec3.T{0, 3, 0})
	if err != nil {
		t.Fatalf("LookRotation with scaled inputs returned error: %v", err)
	}
	if !lookRotationQuatEquals(&quat, &scaled, lookRotationTestTolerance) {
		t.Errorf("quaternion = %v, scaled-input quaternion = %v", quat, scaled)
	}
	if !basisLookRotationEquals(&basis, &scaledBasis, lookRotationTestTolerance) {
		t.Errorf("basis = %v, scaled-input basis = %v", basis, scaledBasis)
	}
	if quat[3] < 0 {
		t.Errorf("quaternion scalar part is negative: %v", quat)
	}

	// Deterministic: repeated calls produce bit-identical results.
	again, againBasis, err := LookRotation(&vec3.T{0.3, -0.7, 0.2}, &vec3.T{0.2, 1, 0.4})
	if err != nil {
		t.Fatalf("LookRotation returned error: %v", err)
	}
	repeated, repeatedBasis, err := LookRotation(&vec3.T{0.3, -0.7, 0.2}, &vec3.T{0.2, 1, 0.4})
	if err != nil {
		t.Fatalf("LookRotation returned error: %v", err)
	}
	if again != repeated || againBasis != repeatedBasis {
		t.Errorf("repeated LookRotation calls differ: %v/%v vs %v/%v", again, againBasis, repeated, repeatedBasis)
	}
}

func TestLookRotationExtremeMagnitudes(t *testing.T) {
	// The result must not depend on the magnitude of the inputs.
	small, _, err := LookRotation(&vec3.T{1e-30, 0, 0}, &vec3.T{0, 1e-30, 0})
	if err != nil {
		t.Fatalf("LookRotation with tiny inputs returned error: %v", err)
	}
	large, _, err := LookRotation(&vec3.T{1e30, 0, 0}, &vec3.T{0, 1e30, 0})
	if err != nil {
		t.Fatalf("LookRotation with huge inputs returned error: %v", err)
	}
	normal, _, err := LookRotation(&vec3.UnitX, &vec3.UnitY)
	if err != nil {
		t.Fatalf("LookRotation returned error: %v", err)
	}
	if !lookRotationQuatEquals(&small, &normal, lookRotationTestTolerance) ||
		!lookRotationQuatEquals(&large, &normal, lookRotationTestTolerance) {
		t.Errorf("magnitude changed result: tiny %v, huge %v, normal %v", small, large, normal)
	}
}

func TestLookRotationInputsUnchanged(t *testing.T) {
	// LookRotation reads its inputs and must not modify them. A shared
	// direction reused across calls would otherwise drift. A non-unit,
	// non-orthogonal pair makes any in-place normalization or
	// orthogonalization visible.
	f := vec3.T{0.3, -0.7, 0.2}
	u := vec3.T{0.2, 3, 0.4}
	originalF, originalU := f, u
	_, _, err := LookRotation(&f, &u)
	if err != nil {
		t.Fatalf("LookRotation returned error: %v", err)
	}
	if f != originalF || u != originalU {
		t.Errorf("LookRotation modified its inputs: forward %v -> %v, up %v -> %v",
			originalF, f, originalU, u)
	}
}

func checkLookRotationFrame(t *testing.T, q *T, basis *Basis) {
	t.Helper()
	if !q.IsUnitQuat(lookRotationTestTolerance) {
		t.Errorf("quaternion %v is not unit length (norm=%v)", q, q.Norm())
	}
	for _, pair := range []struct {
		name string
		a, b *vec3.T
	}{
		{"Right/Up", &basis.Right, &basis.Up},
		{"Right/Forward", &basis.Right, &basis.Forward},
		{"Up/Forward", &basis.Up, &basis.Forward},
	} {
		if lookRotationAbs32(vec3.Dot(pair.a, pair.b)) > lookRotationTestTolerance {
			t.Errorf("basis %s not orthogonal: dot = %v", pair.name, vec3.Dot(pair.a, pair.b))
		}
	}
	for _, v := range []*vec3.T{&basis.Right, &basis.Up, &basis.Forward} {
		if lookRotationAbs32(v.Length()-1) > lookRotationTestTolerance {
			t.Errorf("basis vector %v is not unit length (%v)", v, v.Length())
		}
	}
	// Right x Up must equal -Forward for a right-handed frame.
	cross := vec3.Cross(&basis.Right, &basis.Up)
	negForward := basis.Forward.Inverted()
	if !cross.PracticallyEquals(&negForward, lookRotationTestTolerance) {
		t.Errorf("basis is not right-handed: Right x Up = %v, -Forward = %v", cross, negForward)
	}
}

func basisLookRotationEquals(a, b *Basis, tolerance float32) bool {
	return a.Right.PracticallyEquals(&b.Right, tolerance) &&
		a.Up.PracticallyEquals(&b.Up, tolerance) &&
		a.Forward.PracticallyEquals(&b.Forward, tolerance)
}
