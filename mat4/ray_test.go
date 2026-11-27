package mat4

import (
	stdmath "math"
	"math/rand"
	"testing"

	math "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/mat3"
	"github.com/ungerik/go3d/vec3"
)

const rayEpsilon = 0.00001

// rayIdent returns a fresh identity matrix. The package-level Ident can be
// mutated by other tests, so the ray tests must not share it.
func rayIdent() T {
	var m T
	for i := 0; i < 4; i++ {
		m[i][i] = 1
	}
	return m
}

// unitBox is the [-1,1]^3 box used by most tests.
var unitBox = vec3.Box{
	Min: vec3.T{-1, -1, -1},
	Max: vec3.T{1, 1, 1},
}

func checkRayHit(t *testing.T, hit RayBoxHit, expectedT float32, expectedPoint, expectedNormal vec3.T) {
	t.Helper()
	if !hit.Hit {
		t.Fatalf("expected a hit with T=%v, got a miss", expectedT)
	}
	if math.Abs(hit.T-expectedT) > rayEpsilon {
		t.Errorf("wrong T: got %v, want %v", hit.T, expectedT)
	}
	if !hit.Point.PracticallyEquals(&expectedPoint, rayEpsilon) {
		t.Errorf("wrong point: got %v, want %v", hit.Point, expectedPoint)
	}
	if !hit.Normal.PracticallyEquals(&expectedNormal, rayEpsilon) {
		t.Errorf("wrong normal: got %v, want %v", hit.Normal, expectedNormal)
	}
	if math.Abs(hit.Normal.Length()-1) > rayEpsilon {
		t.Errorf("normal is not unit length: %v", hit.Normal.Length())
	}
}

func checkRayMiss(t *testing.T, hit RayBoxHit, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("expected a miss without error, got error %v", err)
	}
	if hit.Hit {
		t.Fatalf("expected a miss, got hit %+v", hit)
	}
	if hit.T != 0 || !hit.Point.IsZero() || !hit.Normal.IsZero() {
		t.Errorf("miss must return zero fields, got %+v", hit)
	}
}

func TestIntersectRayBoxUnitBox(t *testing.T) {
	origin := vec3.T{3, 0, 0}
	direction := vec3.T{-1, 0, 0}

	ident := rayIdent()
	hit, err := ident.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 2, vec3.T{1, 0, 0}, vec3.T{1, 0, 0})

	// The parameter is measured in units of direction, which need not be
	// normalized. Doubling the direction halves the parameter.
	scaledDirection := vec3.T{-2, 0, 0}
	hit, err = ident.IntersectRayBox(&origin, &scaledDirection, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 1, vec3.T{1, 0, 0}, vec3.T{1, 0, 0})
}

func TestIntersectRayBoxFromInside(t *testing.T) {
	mat := rayIdent()

	// Straight exit through +X.
	origin := vec3.T{0, 0, 0}
	direction := vec3.T{1, 0, 0}
	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 1, vec3.T{1, 0, 0}, vec3.T{1, 0, 0})

	// Exit through the nearest face, +Y at t=0.5.
	origin = vec3.T{0.25, 0.5, 0.5}
	direction = vec3.T{1, 1, 1}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 0.5, vec3.T{0.75, 1, 1}, vec3.T{0, 1, 0})

	// Origin exactly on a face pointing outward reports that face as the exit
	// at T=0 rather than re-entering the box.
	origin = vec3.T{1, 0, 0}
	direction = vec3.T{1, 0, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 0, vec3.T{1, 0, 0}, vec3.T{1, 0, 0})
}

func TestIntersectRayBoxInsideNegativeScale(t *testing.T) {
	mat := rayIdent()
	mat[0][0] = -2
	mat[1][1] = -3
	mat[2][2] = -4

	// The world box spans X in [-2,2]. From the center along +X the ray exits
	// at x=2, which is the local -X face because the axis is flipped.
	origin := vec3.T{0, 0, 0}
	direction := vec3.T{1, 0, 0}
	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 2, vec3.T{2, 0, 0}, vec3.T{1, 0, 0})
}

func TestIntersectRayBoxParallelAxes(t *testing.T) {
	mat := rayIdent()

	// Parallel to the X axis but outside the Y slab: miss.
	origin := vec3.T{0, 2.5, 0}
	direction := vec3.T{1, 0, 0}
	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayMiss(t, hit, err)

	// Parallel to Y and Z, inside both slabs: enters through -X.
	origin = vec3.T{0, 0.5, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 1, vec3.T{1, 0.5, 0}, vec3.T{1, 0, 0})

	// Parallel to X and Z, exiting through +Y.
	origin = vec3.T{0, 0.5, 0}
	direction = vec3.T{0, 1, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 0.5, vec3.T{0, 1, 0}, vec3.T{0, 1, 0})
}

func TestIntersectRayBoxRotated(t *testing.T) {
	var rotated T
	rotated.AssignYRotation(math.Pi / 6) // 30 degrees

	// The local +X axis maps to (cos30, 0, -sin30). Aim at the center of that
	// face from ten units away along its outward normal.
	cos30 := math.Cos(math.Pi / 6)
	sin30 := math.Sin(math.Pi / 6)
	normal := vec3.T{cos30, 0, -sin30}
	faceCenter := vec3.T{cos30, 0, -sin30}
	origin := vec3.T{
		faceCenter[0] + 10*normal[0],
		faceCenter[1],
		faceCenter[2] + 10*normal[2],
	}
	direction := normal.Inverted()

	hit, err := rotated.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 10, faceCenter, normal)

	// A horizontal ray at the same height as the face center hits the box, but
	// a ray offset above the rotated silhouette must miss.
	horizontal := vec3.T{-1, 0, 0}
	origin = vec3.T{3, 0, -0.5}
	hit, err = rotated.IntersectRayBox(&origin, &horizontal, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !hit.Hit {
		t.Fatalf("expected the horizontal ray to hit the rotated box")
	}
	origin = vec3.T{3, 0, 2}
	hit, err = rotated.IntersectRayBox(&origin, &horizontal, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayMiss(t, hit, err)
}

func TestIntersectRayBoxNonUniformScale(t *testing.T) {
	var rotation T
	rotation.AssignYRotation(math.Pi / 6)
	scaling := rayIdent()
	scaling[0][0] = 2
	var mat T
	mat.AssignMul(&rotation, &scaling)
	mat.SetTranslation(&vec3.T{1, 2, 3})

	// Local +X maps to 2*R*X, so the local +X face center maps to
	// translation + (2*cos30, 0, -2*sin30). The outward normal of that face is
	// still R*X = (cos30, 0, -sin30) because scaling changes magnitude, not
	// direction, for an axis-aligned scaling.
	cos30 := math.Cos(math.Pi / 6)
	sin30 := math.Sin(math.Pi / 6)
	normal := vec3.T{cos30, 0, -sin30}
	faceCenter := vec3.T{1 + 2*cos30, 2, 3 - 2*sin30}
	origin := vec3.T{
		faceCenter[0] + 10*normal[0],
		faceCenter[1],
		faceCenter[2] + 10*normal[2],
	}
	direction := normal.Inverted()

	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 10, faceCenter, normal)

	// A vertical ray downwards onto the top face still works with scaling.
	// The local top face lies at world y = 3 above the translated center.
	origin = vec3.T{1, 10, 3}
	direction = vec3.T{0, -1, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 7, vec3.T{1, 3, 3}, vec3.T{0, 1, 0})
}

func TestIntersectRayBoxNegativeScaling(t *testing.T) {
	var rotation T
	rotation.AssignYRotation(math.Pi / 6)
	scaling := rayIdent()
	scaling[0][0] = -2
	var mat T
	mat.AssignMul(&rotation, &scaling)
	mat.SetTranslation(&vec3.T{1, 0, 0})

	// Local +X maps to -2*R*X. The local -X face center therefore maps to
	// translation + 2*R*X and its outward normal is +R*X.
	cos30 := math.Cos(math.Pi / 6)
	sin30 := math.Sin(math.Pi / 6)
	normal := vec3.T{cos30, 0, -sin30}
	faceCenter := vec3.T{1 + 2*cos30, 0, -2 * sin30}
	origin := vec3.T{
		faceCenter[0] + 10*normal[0],
		faceCenter[1],
		faceCenter[2] + 10*normal[2],
	}
	direction := normal.Inverted()

	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 10, faceCenter, normal)

	// Approaching the opposite face hits it with the flipped-again normal,
	// i.e. -R*X.
	normal = vec3.T{-cos30, 0, sin30}
	faceCenter = vec3.T{1 - 2*cos30, 0, 2 * sin30}
	origin = vec3.T{
		faceCenter[0] + 10*normal[0],
		faceCenter[1],
		faceCenter[2] + 10*normal[2],
	}
	direction = normal.Inverted()
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 10, faceCenter, normal)
}

func TestIntersectRayBoxShearNormal(t *testing.T) {
	// A shear maps local y to world y + 0.5*x. The transformed +Y face is
	// tilted, so its outward normal is not the matrix image of (0,1,0); it is
	// the inverse-transpose image, (-0.5, 1, 0) normalized.
	var mat T
	mat[0][0] = 1
	mat[0][1] = 0.5
	mat[1][1] = 1
	mat[2][2] = 1
	mat[3][3] = 1

	invLength := 1 / float32(stdmath.Sqrt(1+0.25))
	normal := vec3.T{-0.5 * invLength, invLength, 0}
	faceCenter := vec3.T{0, 1, 0}
	origin := vec3.T{
		faceCenter[0] + 10*normal[0],
		faceCenter[1] + 10*normal[1],
		faceCenter[2],
	}
	direction := normal.Inverted()

	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 10, faceCenter, normal)
}

func TestIntersectRayBoxZeroThickness(t *testing.T) {
	mat := rayIdent()
	planeBox := vec3.Box{Min: vec3.T{0, -1, -1}, Max: vec3.T{0, 1, 1}}

	origin := vec3.T{3, 0, 0}
	direction := vec3.T{-1, 0, 0}
	hit, err := mat.IntersectRayBox(&origin, &direction, &planeBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 3, vec3.T{0, 0, 0}, vec3.T{1, 0, 0})

	// Parallel to the zero-thickness plane but outside the other slabs: miss.
	origin = vec3.T{0, 2, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &planeBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayMiss(t, hit, err)

	// A ray running inside the zero-thickness plane still exits through the
	// other slabs.
	origin = vec3.T{0, 0, 0}
	direction = vec3.T{0, 1, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &planeBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 1, vec3.T{0, 1, 0}, vec3.T{0, 1, 0})

	// A fully degenerate point box is hit exactly at the point.
	pointBox := vec3.Box{Min: vec3.T{1, 1, 1}, Max: vec3.T{1, 1, 1}}
	origin = vec3.T{4, 1, 1}
	direction = vec3.T{-1, 0, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &pointBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 3, vec3.T{1, 1, 1}, vec3.T{1, 0, 0})

	// A ray that starts inside a zero-thickness box and leaves it reports the
	// face whose outward normal follows the ray, not the opposite face.
	origin = vec3.T{0, 0, 0}
	direction = vec3.T{1, 0, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &planeBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 0, vec3.T{0, 0, 0}, vec3.T{1, 0, 0})

	// The same for the opposite direction.
	direction = vec3.T{-1, 0, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &planeBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 0, vec3.T{0, 0, 0}, vec3.T{-1, 0, 0})

	// A ray that does not pass through the collapsing point misses.
	origin = vec3.T{4, 1.5, 1}
	hit, err = mat.IntersectRayBox(&origin, &direction, &pointBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayMiss(t, hit, err)
}

func TestIntersectRayBoxTangential(t *testing.T) {
	mat := rayIdent()

	// Diagonal ray through an edge; the tie is resolved to the first axis.
	origin := vec3.T{2, 2, 0}
	direction := vec3.T{-1, -1, 0}
	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 1, vec3.T{1, 1, 0}, vec3.T{1, 0, 0})

	// Ray running exactly in the top face plane.
	origin = vec3.T{-2, 1, 0}
	direction = vec3.T{1, 0, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 1, vec3.T{-1, 1, 0}, vec3.T{-1, 0, 0})

	// Corner exit from inside resolves to the first tied axis.
	origin = vec3.T{0.5, 0.5, 0.5}
	direction = vec3.T{1, 1, 1}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayHit(t, hit, 0.5, vec3.T{1, 1, 1}, vec3.T{1, 0, 0})
}

func TestIntersectRayBoxMisses(t *testing.T) {
	mat := rayIdent()
	origin := vec3.T{3, 0, 0}

	// The box is entirely behind the origin.
	direction := vec3.T{1, 0, 0}
	hit, err := mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayMiss(t, hit, err)

	// Passing beside the box.
	origin = vec3.T{3, 3, 3}
	direction = vec3.T{-1, 0, 0}
	hit, err = mat.IntersectRayBox(&origin, &direction, &unitBox)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	checkRayMiss(t, hit, err)
}

func TestIntersectRayBoxInvalidInput(t *testing.T) {
	mat := rayIdent()
	origin := vec3.T{3, 0, 0}
	direction := vec3.T{-1, 0, 0}
	nan := float32(stdmath.NaN())
	inf := float32(stdmath.Inf(1))

	singularAffine := rayIdent()
	singularAffine[0][0] = 0

	nanMatrix := rayIdent()
	nanMatrix[0][0] = nan

	var perspective T
	perspective.AssignPerspective(math.Pi/3, 1.5, 0.1, 100)

	underflowing := rayIdent()
	underflowing[0][0] = 1e-40

	cases := []struct {
		name      string
		matrix    *T
		origin    *vec3.T
		direction *vec3.T
		box       *vec3.Box
		want      error
	}{
		{"nan origin", &mat, &vec3.T{nan, 0, 0}, &direction, &unitBox, ErrRayOrigin},
		{"inf origin", &mat, &vec3.T{inf, 0, 0}, &direction, &unitBox, ErrRayOrigin},
		{"zero direction", &mat, &origin, &vec3.T{0, 0, 0}, &unitBox, ErrRayDirection},
		{"nan direction", &mat, &origin, &vec3.T{nan, 0, 0}, &unitBox, ErrRayDirection},
		{"inf direction", &mat, &origin, &vec3.T{0, 0, inf}, &unitBox, ErrRayDirection},
		{"nan box min", &mat, &origin, &direction, &vec3.Box{Min: vec3.T{nan, -1, -1}, Max: vec3.T{1, 1, 1}}, ErrRayBox},
		{"inf box max", &mat, &origin, &direction, &vec3.Box{Min: vec3.T{-1, -1, -1}, Max: vec3.T{1, inf, 1}}, ErrRayBox},
		{"inverted box", &mat, &origin, &direction, &vec3.Box{Min: vec3.T{1, 1, 1}, Max: vec3.T{-1, -1, -1}}, ErrRayBox},
		{"nan matrix", &nanMatrix, &origin, &direction, &unitBox, ErrRayMatrix},
		{"perspective matrix", &perspective, &origin, &direction, &unitBox, ErrRayNonAffine},
		{"singular matrix", &singularAffine, &origin, &direction, &unitBox, ErrRaySingular},
		{"underflowing matrix", &underflowing, &origin, &direction, &unitBox, ErrRaySingular},
	}

	for _, c := range cases {
		hit, err := c.matrix.IntersectRayBox(c.origin, c.direction, c.box)
		if err == nil {
			t.Errorf("%s: expected error %v, got hit %+v", c.name, c.want, hit)
			continue
		}
		if err != c.want {
			t.Errorf("%s: got error %q, want %q", c.name, err, c.want)
		}
		if hit.Hit || hit.T != 0 {
			t.Errorf("%s: invalid input must not report a hit: %+v", c.name, hit)
		}
	}
}

func TestIntersectRayBoxKeepsInputs(t *testing.T) {
	var mat T
	mat.AssignYRotation(math.Pi / 6)
	mat.SetTranslation(&vec3.T{1, 2, 3})
	box := unitBox
	origin := vec3.T{3, 0, -0.5}
	direction := vec3.T{-1, 0, 0}

	matBefore := mat
	boxBefore := box
	originBefore := origin
	directionBefore := direction

	_, err := mat.IntersectRayBox(&origin, &direction, &box)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if mat != matBefore {
		t.Errorf("matrix was modified: %v -> %v", matBefore, mat)
	}
	if box != boxBefore {
		t.Errorf("box was modified: %v -> %v", boxBefore, box)
	}
	if origin != originBefore || direction != directionBefore {
		t.Errorf("ray was modified")
	}
}

func TestBoxIntersectsUnchanged(t *testing.T) {
	// The existing Box.Intersects behaviour must not be affected by the ray
	// query. These are the same samples as TestBoxIntersection.
	bb1 := vec3.Box{Min: vec3.T{0, 0, 0}, Max: vec3.T{1, 1, 1}}
	bb2 := vec3.Box{Min: vec3.T{1, 1, 1}, Max: vec3.T{2, 2, 2}}
	if !bb1.Intersects(&bb2) {
		t.Fatalf("touching boxes must still intersect")
	}
	bb3 := vec3.Box{Min: vec3.T{1, 2, 1}, Max: vec3.T{2, 3, 2}}
	if bb1.Intersects(&bb3) {
		t.Fatalf("separated boxes must not intersect")
	}
}

// TestIntersectRayBoxRandomCrossCheck verifies hit points and normals
// geometrically for random transforms, rays and boxes: the hit point must map
// into the local box, and the normal must be a unit vector that maps back to an
// axis-aligned local face normal and points away from the box interior.
func TestIntersectRayBoxRandomCrossCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	box := vec3.Box{Min: vec3.T{-1, -0.5, 0}, Max: vec3.T{2, 1.5, 3}}

	for i := 0; i < 500; i++ {
		var rotY, rotX T
		rotY.AssignYRotation(float32(rng.Float64() * 2 * stdmath.Pi))
		rotX.AssignXRotation(float32(rng.Float64() * 2 * stdmath.Pi))
		var m T
		m.AssignMul(&rotY, &rotX)
		m.ScaleVec3(&vec3.T{
			float32(0.25 + rng.Float64()*3),
			float32(0.25 + rng.Float64()*3),
			float32(0.25 + rng.Float64()*3),
		})
		m.SetTranslation(&vec3.T{
			float32((rng.Float64() - 0.5) * 10),
			float32((rng.Float64() - 0.5) * 10),
			float32((rng.Float64() - 0.5) * 10),
		})

		origin := vec3.T{
			float32((rng.Float64() - 0.5) * 20),
			float32((rng.Float64() - 0.5) * 20),
			float32((rng.Float64() - 0.5) * 20),
		}
		direction := vec3.T{
			float32(rng.Float64()*2 - 1),
			float32(rng.Float64()*2 - 1),
			float32(rng.Float64()*2 - 1),
		}
		if direction.LengthSqr() < 1e-4 {
			continue
		}

		hit, err := m.IntersectRayBox(&origin, &direction, &box)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !hit.Hit {
			continue
		}

		var affine mat3.T
		for col := 0; col < 3; col++ {
			affine[col] = vec3.T{m[col][0], m[col][1], m[col][2]}
		}
		inverse, err := affine.Inverted()
		if err != nil {
			t.Fatalf("could not invert matrix: %v", err)
		}
		translation := vec3.T{m[3][0], m[3][1], m[3][2]}
		offsetOrigin := vec3.T{origin[0] - translation[0], origin[1] - translation[1], origin[2] - translation[2]}
		offsetPoint := vec3.T{hit.Point[0] - translation[0], hit.Point[1] - translation[1], hit.Point[2] - translation[2]}
		localOrigin := inverse.MulVec3(&offsetOrigin)
		localPoint := inverse.MulVec3(&offsetPoint)

		// The hit point must map into the local box.
		const slack = 0.001
		for axis := 0; axis < 3; axis++ {
			if localPoint[axis] < box.Min[axis]-slack || localPoint[axis] > box.Max[axis]+slack {
				t.Fatalf("hit point %v is outside the local box: %v", hit.Point, localPoint)
			}
		}
		if hit.T < 0 {
			t.Fatalf("hit T must be non-negative: %v", hit.T)
		}

		// The world normal must be unit length.
		if math.Abs(hit.Normal.Length()-1) > 1e-4 {
			t.Fatalf("normal is not unit length: %v", hit.Normal.Length())
		}

		// The world normal must correspond to an axis-aligned local face
		// normal, i.e. transposing the linear part maps it back onto an axis.
		var linear mat3.T
		for col := 0; col < 3; col++ {
			linear[col] = vec3.T{m[col][0], m[col][1], m[col][2]}
		}
		transposed := linear.Transposed()
		localNormal := transposed.MulVec3(&hit.Normal)
		localNormal.Normalize()
		absSum := math.Abs(localNormal[0]) + math.Abs(localNormal[1]) + math.Abs(localNormal[2])
		if math.Abs(absSum-1) > 0.001 {
			t.Fatalf("normal %v is not axis aligned in local space: %v", hit.Normal, localNormal)
		}

		dot := vec3.Dot(&hit.Normal, &direction)
		if box.ContainsPoint(&localOrigin) {
			// An exit hit: the normal follows the ray.
			if dot <= 0 {
				t.Fatalf("exit normal must follow the ray: normal=%v dir=%v", hit.Normal, direction)
			}
		} else {
			// An entry hit: the normal opposes the ray.
			if hit.T > slack && dot >= 0 {
				t.Fatalf("entry normal must oppose the ray: normal=%v dir=%v", hit.Normal, direction)
			}
		}
	}
}
