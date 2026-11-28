package mat4

import (
	"errors"
	math "math"
	"testing"

	"github.com/ungerik/go3d/float64/vec4"
)

const obliqueEpsilon = 1e-9

// obliquePerspective returns a symmetric perspective projection with the
// OpenGL depth convention.
func obliquePerspective(fovy, aspect, znear, zfar float64) T {
	var m T
	m.AssignPerspective(fovy, aspect, znear, zfar)
	return m
}

// obliqueFrustum returns an asymmetric perspective projection.
func obliqueFrustum(left, right, bottom, top, znear, zfar float64) T {
	var m T
	m.AssignFrustum(left, right, bottom, top, znear, zfar)
	return m
}

// nearPlane returns the view-space plane of an OpenGL near plane at distance
// znear, oriented with the camera on its negative side.
func nearPlane(znear float64) vec4.T {
	return vec4.T{0, 0, -1, -znear}
}

// projectionNDC applies the projection to a view-space point and performs the
// perspective divide. It returns the NDC coordinates and the clip-space w.
func projectionNDC(mat *T, point vec4.T) (vec4.T, float64) {
	clip := mat.MulVec4(&point)
	w := clip[3]
	return vec4.T{clip[0] / w, clip[1] / w, clip[2] / w, 1}, w
}

func matsAlmostEqual(a, b *T, eps float64) bool {
	for col := 0; col < 4; col++ {
		for row := 0; row < 4; row++ {
			if math.Abs(a[col][row]-b[col][row]) > eps {
				return false
			}
		}
	}
	return true
}

func TestObliqueNearPlaneMatchesOriginalForNearPlane(t *testing.T) {
	cases := []struct {
		name string
		proj T
		plan vec4.T
	}{
		{"perspective near 1", obliquePerspective(math.Pi/4, 16.0/9.0, 1, 1000), nearPlane(1)},
		{"perspective near 0.1", obliquePerspective(math.Pi/3, 4.0/3.0, 0.1, 500), nearPlane(0.1)},
		{"frustum", obliqueFrustum(-0.5, 1, -0.4, 0.6, 0.25, 200), nearPlane(0.25)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.proj.ObliqueNearPlane(&tc.plan)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !matsAlmostEqual(&got, &tc.proj, 1e-9) {
				t.Errorf("near plane should reproduce the original projection\n got: %v\nwant: %v", got, tc.proj)
			}
		})
	}
}

func TestObliqueNearPlaneScalingInvariant(t *testing.T) {
	proj := obliquePerspective(math.Pi/4, 1.5, 1, 1000)
	plane := vec4.T{0.2, -0.1, -1, -1.3}
	scaledPlane := vec4.T{plane[0] * 3, plane[1] * 3, plane[2] * 3, plane[3] * 3}

	a, err := proj.ObliqueNearPlane(&plane)
	if err != nil {
		t.Fatalf("unexpected error for base plane: %v", err)
	}
	b, err := proj.ObliqueNearPlane(&scaledPlane)
	if err != nil {
		t.Fatalf("unexpected error for scaled plane: %v", err)
	}
	if !matsAlmostEqual(&a, &b, 1e-9) {
		t.Errorf("scaling the plane must not change the result\n a: %v\n b: %v", a, b)
	}
}

func TestObliqueNearPlanePreservesFieldOfView(t *testing.T) {
	proj := obliqueFrustum(-0.7, 0.9, -0.5, 0.4, 0.5, 100)
	plane := vec4.T{0.3, -0.2, -1, -1.1}

	got, err := proj.ObliqueNearPlane(&plane)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for col := 0; col < 4; col++ {
		for row := 0; row < 2; row++ {
			if got[col][row] != proj[col][row] {
				t.Errorf("entry [%d][%d] changed from %v to %v", col, row, proj[col][row], got[col][row])
			}
		}
	}
	if got[2][3] != -1 || got[3][3] != 0 || got[0][3] != 0 || got[1][3] != 0 {
		t.Errorf("w row changed: %v", [4]float64{got[0][3], got[1][3], got[2][3], got[3][3]})
	}
}

func TestObliqueNearPlaneDoesNotModifyReceiver(t *testing.T) {
	proj := obliquePerspective(math.Pi/4, 1.5, 1, 100)
	before := proj
	plane := vec4.T{0.3, 0, -1, -1}

	if _, err := proj.ObliqueNearPlane(&plane); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if proj != before {
		t.Errorf("ObliqueNearPlane modified the receiver\n got: %v\nwant: %v", proj, before)
	}

	if _, err := ObliqueNearPlane(&proj, &plane); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if proj != before {
		t.Errorf("package function modified the projection\n got: %v\nwant: %v", proj, before)
	}
}

func TestObliqueNearPlaneTiltedPlaneBecomesNearBoundary(t *testing.T) {
	proj := obliquePerspective(math.Pi/3, 1.5, 1, 1000)
	// A plane tilted around the Y axis, through (0, 0, -1):
	// 0.3*x - z - 1 = 0  =>  z = 0.3*x - 1.
	plane := vec4.T{0.3, 0, -1, -1}

	got, err := proj.ObliqueNearPlane(&plane)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Two points on the plane at different x positions.
	points := []vec4.T{
		{-0.3, 0, -1.09, 1},
		{0.5, 0, -0.85, 1},
	}
	for i, p := range points {
		if d := plane[0]*p[0] + plane[1]*p[1] + plane[2]*p[2] + plane[3]*p[3]; math.Abs(d) > 1e-9 {
			t.Fatalf("test point %d does not lie on the plane: %v", i, d)
		}
		ndc, w := projectionNDC(&got, p)
		if w <= 0 {
			t.Errorf("point %d ended up behind the camera: w=%v", i, w)
		}
		if math.Abs(ndc[2]-(-1)) > 1e-9 {
			t.Errorf("point %d not on the near boundary: z_ndc=%v, want -1", i, ndc[2])
		}
	}

	// The two different x positions must still differ horizontally, proving
	// the side clipping was not collapsed.
	ndc0, _ := projectionNDC(&got, points[0])
	ndc1, _ := projectionNDC(&got, points[1])
	if math.Abs(ndc0[0]-ndc1[0]) < 0.01 {
		t.Errorf("expected different x_ndc for points at different x, got %v and %v", ndc0[0], ndc1[0])
	}
	if math.Abs(ndc0[0]) > 1 || math.Abs(ndc1[0]) > 1 {
		t.Errorf("side clipping broken, x_ndc out of range: %v, %v", ndc0[0], ndc1[0])
	}
}

func TestObliqueNearPlaneSidePlanesStillClip(t *testing.T) {
	proj := obliquePerspective(math.Pi/3, 1.5, 1, 100)
	plane := vec4.T{0.25, 0, -1, -1}

	got, err := proj.ObliqueNearPlane(&plane)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for _, x := range []float64{-0.2, 0, 0.2} {
		z := -(plane[0]*x + plane[3]) / plane[2]
		ndc, w := projectionNDC(&got, vec4.T{x, 0, z, 1})
		if w <= 0 {
			continue
		}
		if math.Abs(ndc[0]) >= 1 {
			t.Errorf("point (%v,0,%v) on the near plane is outside the side planes: x_ndc=%v", x, z, ndc[0])
		}
	}

	ndc, w := projectionNDC(&got, vec4.T{3, 0, -1, 1})
	if w <= 0 {
		t.Fatalf("point behind camera: w=%v", w)
	}
	if math.Abs(ndc[0]) <= 1 {
		t.Errorf("point far to the right should be clipped by the side plane, x_ndc=%v", ndc[0])
	}
}

func TestObliqueNearPlaneKeepsNearSideClipped(t *testing.T) {
	proj := obliquePerspective(math.Pi/4, 1, 0.5, 100)
	plane := vec4.T{0, 0, -1, -1}

	got, err := proj.ObliqueNearPlane(&plane)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := vec4.T{0, 0, -0.75, 1}
	ndc, _ := projectionNDC(&got, p)
	if !(ndc[2] < -1) {
		t.Errorf("point in front of the near plane should be clipped, z_ndc=%v", ndc[2])
	}
}

func TestObliqueNearPlaneFarPlaneRemainsValid(t *testing.T) {
	const znear, zfar = 1, 1000
	proj := obliquePerspective(math.Pi/4, 1, znear, zfar)
	plane := vec4.T{0.3, 0, -1, -1}

	got, err := proj.ObliqueNearPlane(&plane)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	signX := float64(1)
	signY := float64(0)
	qx := (signX + proj[2][0]) / proj[0][0]
	qy := (signY + proj[2][1]) / proj[1][1]
	qz := float64(-1)
	qw := (1 + proj[2][2]) / proj[3][2]
	corner := vec4.T{qx / qw, qy / qw, qz / qw, 1}

	ndc, w := projectionNDC(&got, corner)
	if w <= 0 {
		t.Fatalf("far corner behind camera: w=%v", w)
	}
	if math.Abs(ndc[2]-1) > 1e-6 {
		t.Errorf("far corner no longer maps to z_ndc=1: got %v", ndc[2])
	}

	farther := vec4.T{corner[0] * 2, corner[1] * 2, corner[2] * 2, 1}
	ndc, _ = projectionNDC(&got, farther)
	if !(ndc[2] > 1) {
		t.Errorf("point beyond the far corner should be clipped, z_ndc=%v", ndc[2])
	}
}

func TestObliqueNearPlaneErrors(t *testing.T) {
	proj := obliquePerspective(math.Pi/4, 1, 1, 100)

	nan := math.NaN()
	inf := math.Inf(1)

	nanMatrix := proj
	nanMatrix[1][1] = nan

	singularZeroColumn := proj
	singularZeroColumn[0][0] = 0

	singularZeroY := proj
	singularZeroY[1][1] = 0

	singularZeroW := proj
	singularZeroW[3][2] = 0

	singularDuplicate := proj
	singularDuplicate[1] = singularDuplicate[0]
	singularDuplicate[1][3] = 0

	ortho := T{}
	ortho.AssignOrthogonalProjection(-1, 1, -1, 1, 0.1, 100)

	tests := []struct {
		name  string
		mat   T
		plane *vec4.T
		want  error
	}{
		{"nil plane", proj, nil, ErrObliquePlane},
		{"zero normal", proj, &vec4.T{0, 0, 0, -1}, ErrObliquePlane},
		{"plane through camera", proj, &vec4.T{0, 0, -1, 0}, ErrObliquePlaneThroughCamera},
		{"wrong orientation", proj, &vec4.T{0, 0, 1, 1}, ErrObliquePlaneOrientation},
		{"non-finite plane", proj, &vec4.T{nan, 0, -1, -1}, ErrObliqueNonFinite},
		{"non-finite matrix", nanMatrix, &vec4.T{0, 0, -1, -1}, ErrObliqueNonFinite},
		{"orthographic matrix", ortho, &vec4.T{0, 0, -1, -1}, ErrObliqueProjection},
		{"zero x scale", singularZeroColumn, &vec4.T{0, 0, -1, -1}, ErrObliqueSingularMatrix},
		{"zero y scale", singularZeroY, &vec4.T{0, 0, -1, -1}, ErrObliqueSingularMatrix},
		{"zero depth column", singularZeroW, &vec4.T{0, 0, -1, -1}, ErrObliqueSingularMatrix},
		{"singular determinant", singularDuplicate, &vec4.T{0, 0, -1, -1}, ErrObliqueSingularMatrix},
		{"plane beyond far corner", proj, &vec4.T{0, 0, -1, -101}, ErrObliqueDegenerate},
		{"infinite plane", proj, &vec4.T{0, 0, -1, inf}, ErrObliqueNonFinite},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.mat.ObliqueNearPlane(tc.plane)
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
			if got != Zero {
				t.Errorf("error case must return the zero matrix, got %v", got)
			}
		})
	}
}

func TestAssignObliqueNearPlane(t *testing.T) {
	proj := obliquePerspective(math.Pi/4, 1, 1, 100)
	plane := vec4.T{0.2, 0.1, -1, -1.05}

	want, err := proj.ObliqueNearPlane(&plane)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	got := proj
	if err := got.AssignObliqueNearPlane(&plane); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != want {
		t.Errorf("AssignObliqueNearPlane differs from ObliqueNearPlane\n got: %v\nwant: %v", got, want)
	}

	bad := proj
	before := bad
	if err := bad.AssignObliqueNearPlane(&vec4.T{0, 0, 1, 1}); !errors.Is(err, ErrObliquePlaneOrientation) {
		t.Fatalf("error = %v, want %v", err, ErrObliquePlaneOrientation)
	}
	if bad != before {
		t.Errorf("AssignObliqueNearPlane modified the matrix on error")
	}
}

func TestObliqueNearPlanePlaneOnAxisAtDifferentDepths(t *testing.T) {
	proj := obliquePerspective(math.Pi/4, 1.25, 0.5, 300)

	planes := []vec4.T{
		{0, 0, -1, -0.5},
		{0.4, 0.2, -1, -1.0},
		{0.2, -0.35, -1, -2.5},
	}
	for _, plane := range planes {
		got, err := proj.ObliqueNearPlane(&plane)
		if err != nil {
			t.Fatalf("unexpected error for plane %v: %v", plane, err)
		}
		for _, x := range []float64{-0.6, 0, 0.4} {
			for _, y := range []float64{-0.3, 0.2} {
				z := -(plane[0]*x + plane[1]*y + plane[3]) / plane[2]
				p := vec4.T{x, y, z, 1}
				ndc, w := projectionNDC(&got, p)
				if w <= 0 {
					continue
				}
				if math.Abs(ndc[2]-(-1)) > 1e-9 {
					t.Errorf("plane %v point (%v,%v,%v) has z_ndc=%v, want -1", plane, x, y, z, ndc[2])
				}
			}
		}
	}
}
