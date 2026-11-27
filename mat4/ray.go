package mat4

import (
	"errors"
	"math"

	"github.com/ungerik/go3d/mat3"
	"github.com/ungerik/go3d/vec3"
)

// Errors returned by IntersectRayBox for invalid input.
// A ray that misses a valid box is not an error.
var (
	// ErrRayOrigin reports a ray origin with non-finite components.
	ErrRayOrigin = errors.New("mat4: ray origin must be finite")

	// ErrRayDirection reports a zero or non-finite ray direction.
	ErrRayDirection = errors.New("mat4: ray direction must be finite and non-zero")

	// ErrRayBox reports box bounds that are non-finite or have Min greater than Max.
	ErrRayBox = errors.New("mat4: ray box bounds must be finite with Min not greater than Max")

	// ErrRayMatrix reports a matrix with non-finite components.
	ErrRayMatrix = errors.New("mat4: ray box matrix must be finite")

	// ErrRayNonAffine reports a matrix whose last row is not (0, 0, 0, 1).
	ErrRayNonAffine = errors.New("mat4: ray box intersection requires an affine matrix with last row 0 0 0 1")

	// ErrRaySingular reports a matrix whose 3x3 linear part can not be inverted reliably.
	ErrRaySingular = errors.New("mat4: ray box intersection requires a non-singular matrix")
)

// RayBoxHit holds the closest intersection of a ray with a transformed box.
type RayBoxHit struct {
	// Hit reports whether the ray intersects the box.
	Hit bool

	// T is the ray parameter of the closest non-negative intersection, so
	// Point = origin + T*direction. If direction is normalized, T is the
	// world-space distance from the origin. T is zero if Hit is false.
	T float32

	// Point is the world-space intersection point. It is zero if Hit is false.
	Point vec3.T

	// Normal is the outward world-space unit normal of the hit face.
	// It is zero if Hit is false.
	Normal vec3.T
}

func rayFinite(x float32) bool {
	return !math.IsNaN(float64(x)) && !math.IsInf(float64(x), 0)
}

func rayFiniteVec3(v *vec3.T) bool {
	return rayFinite(v[0]) && rayFinite(v[1]) && rayFinite(v[2])
}

// IntersectRayBox returns the closest intersection of the world-space ray
// origin + T*direction with the local-space box transformed into world space
// by mat.
//
// direction must be non-zero and need not be normalized. The returned T is
// measured in units of direction, so a normalized direction makes T the
// world-space distance from origin to the hit point.
//
// mat must be a finite affine matrix (last row 0, 0, 0, 1) with a non-singular
// 3x3 linear part. box may be degenerate: a box with zero thickness on one or
// more axes is supported and hit when the ray reaches it.
//
// The returned face depends on where the ray starts. From outside the box the
// entry face is reported. From inside the box the exit face is reported. When
// the origin lies exactly on the box, the touched face is reported. In every
// case the normal points away from the box interior, so it opposes the
// direction for an entering hit and follows the direction for a leaving one.
// Tangential hits on faces, edges and corners are reported; a tie between
// slabs is resolved to the lowest axis index, which makes the normal of an
// edge, corner or zero-thickness hit deterministic.
//
// The returned normal is the outward world-space unit normal of the hit face.
// It is derived from the inverse transpose of the matrix, which keeps it
// perpendicular to the transformed face for non-uniform and negative scaling.
//
// A ray that misses the box returns a RayBoxHit with Hit false, zero fields and
// a nil error. Invalid input is reported through ErrRayOrigin,
// ErrRayDirection, ErrRayBox, ErrRayMatrix, ErrRayNonAffine and ErrRaySingular.
func (mat *T) IntersectRayBox(origin, direction *vec3.T, box *vec3.Box) (RayBoxHit, error) {
	var miss RayBoxHit

	if !rayFiniteVec3(origin) {
		return miss, ErrRayOrigin
	}
	if !rayFiniteVec3(direction) ||
		(direction[0] == 0 && direction[1] == 0 && direction[2] == 0) {
		return miss, ErrRayDirection
	}
	if !rayFiniteVec3(&box.Min) || !rayFiniteVec3(&box.Max) ||
		box.Min[0] > box.Max[0] ||
		box.Min[1] > box.Max[1] ||
		box.Min[2] > box.Max[2] {
		return miss, ErrRayBox
	}
	for col := 0; col < 4; col++ {
		for row := 0; row < 4; row++ {
			if !rayFinite(mat[col][row]) {
				return miss, ErrRayMatrix
			}
		}
	}
	if mat[0][3] != 0 || mat[1][3] != 0 || mat[2][3] != 0 || mat[3][3] != 1 {
		return miss, ErrRayNonAffine
	}

	var linear mat3.T
	for col := 0; col < 3; col++ {
		linear[col] = vec3.T{mat[col][0], mat[col][1], mat[col][2]}
	}
	inverse, err := linear.Inverted()
	if err != nil {
		return miss, ErrRaySingular
	}
	for col := 0; col < 3; col++ {
		if !rayFiniteVec3(&inverse[col]) {
			return miss, ErrRaySingular
		}
	}

	// A direction is not affected by the translation part of the matrix.
	translation := vec3.T{mat[3][0], mat[3][1], mat[3][2]}
	offset := vec3.T{
		origin[0] - translation[0],
		origin[1] - translation[1],
		origin[2] - translation[2],
	}
	localOrigin := inverse.MulVec3(&offset)
	localDirection := inverse.MulVec3(direction)
	if localDirection[0] == 0 && localDirection[1] == 0 && localDirection[2] == 0 {
		// The linear part is numerically singular even though its determinant
		// was representable as non-zero.
		return miss, ErrRaySingular
	}

	// Slab test in local space. Affine transformations preserve the ray
	// parameter, so T is the same in local and world space.
	tNear := float32(math.Inf(-1))
	tFar := float32(math.Inf(1))
	entryAxis := 0
	exitAxis := 0

	for axis := 0; axis < 3; axis++ {
		d := localDirection[axis]
		if d == 0 {
			// Parallel to the slab: the origin must lie between the bounds.
			if localOrigin[axis] < box.Min[axis] || localOrigin[axis] > box.Max[axis] {
				return miss, nil
			}
			continue
		}
		t1 := (box.Min[axis] - localOrigin[axis]) / d
		t2 := (box.Max[axis] - localOrigin[axis]) / d
		if t1 > t2 {
			t1, t2 = t2, t1
		}
		// Strict comparisons keep the first (lowest index) axis on ties,
		// which makes edge, corner and zero-thickness normals deterministic.
		if t1 > tNear {
			tNear = t1
			entryAxis = axis
		}
		if t2 < tFar {
			tFar = t2
			exitAxis = axis
		}
		if tNear > tFar {
			return miss, nil
		}
	}

	if tFar < 0 {
		// The whole box is behind the ray origin.
		return miss, nil
	}

	// A ray that starts on a zero-thickness box and leaves it only touches the
	// box: tNear and tFar coincide at the origin. Report the exit face in that
	// case so the outward normal follows the ray instead of pointing back into
	// the box. Tangential grazes from outside have a distinct origin and keep
	// the regular entry convention.
	startOnBox := tNear == tFar && box.ContainsPoint(&localOrigin)

	var t float32
	var localNormal vec3.T
	if tNear >= 0 && !startOnBox {
		t = tNear
		if localDirection[entryAxis] > 0 {
			localNormal[entryAxis] = -1
		} else {
			localNormal[entryAxis] = 1
		}
	} else {
		// The origin is inside or on the box, so report the exit face.
		t = tFar
		if localDirection[exitAxis] > 0 {
			localNormal[exitAxis] = 1
		} else {
			localNormal[exitAxis] = -1
		}
	}
	if !rayFinite(t) {
		return miss, nil
	}

	// Normals transform with the inverse transpose, not with the matrix itself.
	normalMatrix := inverse.Transposed()
	worldNormal := normalMatrix.MulVec3(&localNormal)
	lengthSqr := worldNormal.LengthSqr()
	if lengthSqr == 0 || !rayFinite(lengthSqr) {
		return miss, ErrRaySingular
	}
	worldNormal.Scale(1 / float32(math.Sqrt(float64(lengthSqr))))

	// Keep the normal outward even for reflections. For a valid hit the entry
	// normal opposes the direction and the exit normal follows it.
	if tNear >= 0 && !startOnBox {
		if vec3.Dot(&worldNormal, direction) > 0 {
			worldNormal.Invert()
		}
	} else {
		if vec3.Dot(&worldNormal, direction) < 0 {
			worldNormal.Invert()
		}
	}

	point := vec3.T{
		origin[0] + t*direction[0],
		origin[1] + t*direction[1],
		origin[2] + t*direction[2],
	}

	return RayBoxHit{
		Hit:    true,
		T:      t,
		Point:  point,
		Normal: worldNormal,
	}, nil
}
