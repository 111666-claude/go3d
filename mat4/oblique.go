package mat4

import (
	"errors"
	stdmath "math"

	"github.com/ungerik/go3d/vec4"
)

// Errors returned by ObliqueNearPlane and AssignObliqueNearPlane for input
// that cannot produce a valid projection.
var (
	// ErrObliqueNonFinite reports a matrix or plane containing NaN or Inf.
	ErrObliqueNonFinite = errors.New("mat4: oblique near plane requires finite matrix and plane values")

	// ErrObliquePlane reports a nil plane or a plane whose XYZ normal is zero.
	ErrObliquePlane = errors.New("mat4: oblique near plane requires a non-zero plane normal")

	// ErrObliquePlaneThroughCamera reports a plane containing the camera origin.
	ErrObliquePlaneThroughCamera = errors.New("mat4: oblique near plane must not pass through the camera")

	// ErrObliquePlaneOrientation reports a plane whose normal points towards
	// the camera, which would place the camera on the visible side of the plane.
	ErrObliquePlaneOrientation = errors.New("mat4: oblique near plane normal must point away from the camera")

	// ErrObliqueProjection reports a matrix that is not an OpenGL-style
	// perspective projection with w_clip = -z_view, as built by
	// AssignPerspective or AssignFrustum.
	ErrObliqueProjection = errors.New("mat4: oblique near plane requires an OpenGL-style perspective projection")

	// ErrObliqueSingularMatrix reports a singular projection matrix or one of
	// its required entries being zero.
	ErrObliqueSingularMatrix = errors.New("mat4: oblique near plane requires a non-singular projection matrix")

	// ErrObliqueDegenerate reports a plane that does not cut the view frustum
	// in a way that yields a usable near boundary, for example a plane that
	// lies beyond the far corner of the frustum.
	ErrObliqueDegenerate = errors.New("mat4: oblique near plane is degenerate for this projection")
)

// obliqueFinite reports whether x is neither NaN nor an infinity.
func obliqueFinite(x float32) bool {
	f := float64(x)
	return !stdmath.IsNaN(f) && !stdmath.IsInf(f, 0)
}

// obliqueFinite64 reports whether x is neither NaN nor an infinity.
func obliqueFinite64(x float64) bool {
	return !stdmath.IsNaN(x) && !stdmath.IsInf(x, 0)
}

// obliqueSign returns 1, -1 or 0 for a positive, negative or zero value.
// It selects the frustum corner opposite to the clipping plane.
func obliqueSign(x float32) float32 {
	switch {
	case x > 0:
		return 1
	case x < 0:
		return -1
	default:
		return 0
	}
}

// ObliqueNearPlane returns a copy of the perspective projection matrix mat
// whose near clipping plane is replaced by the given view-space plane.
// mat itself is not modified; use AssignObliqueNearPlane to modify it in place.
//
// plane holds the homogeneous plane coefficients (a, b, c, d), so points p
// satisfy a*p.x + b*p.y + c*p.z + d = 0. The XYZ part is the plane normal and
// must be non-zero; it does not have to be unit length. Because the camera is
// at the view-space origin, the camera lies on the negative side of the plane:
// the signed distance d/|(a, b, c)| must be negative, so the normal points away
// from the camera into the visible half-space. A plane through the camera or a
// plane with the opposite orientation is rejected.
//
// The X and Y rows of mat are left untouched, so the horizontal and vertical
// field of view and any off-center frustum shift are preserved. Only the third
// row, which maps view-space depth to clip-space depth, is replaced. A point on
// the given plane then has z_clip = z_view and, because w_clip = -z_view, ends
// up exactly on the near depth boundary z_ndc = -1. Points on the camera side
// of the plane are clipped, while the side planes and a valid far plane are
// retained.
//
// When plane is the original near plane of mat, the result is equivalent to
// mat. The construction follows the standard oblique near-plane technique and,
// like it, also moves the far plane so that the frustum stays closed.
//
// mat must be a perspective projection in the OpenGL convention produced by
// AssignPerspective or AssignFrustum, that is w_clip = -z_view, and must be
// non-singular. Both the matrix and the plane must be finite.
//
// On error a zero matrix is returned, together with ErrObliqueNonFinite,
// ErrObliquePlane, ErrObliquePlaneThroughCamera, ErrObliquePlaneOrientation,
// ErrObliqueProjection, ErrObliqueSingularMatrix or ErrObliqueDegenerate.
func (mat *T) ObliqueNearPlane(plane *vec4.T) (T, error) {
	if plane == nil {
		return T{}, ErrObliquePlane
	}

	for col := 0; col < 4; col++ {
		for row := 0; row < 4; row++ {
			if !obliqueFinite(mat[col][row]) {
				return T{}, ErrObliqueNonFinite
			}
		}
	}
	for i := 0; i < 4; i++ {
		if !obliqueFinite(plane[i]) {
			return T{}, ErrObliqueNonFinite
		}
	}

	// The normal must describe a real plane. The length is computed in
	// float64 so that the same checks work for the float32 and float64
	// implementations and cannot overflow for float32 inputs.
	nx, ny, nz := float64(plane[0]), float64(plane[1]), float64(plane[2])
	normalLength := stdmath.Sqrt(nx*nx + ny*ny + nz*nz)
	if normalLength == 0 || !obliqueFinite64(normalLength) {
		return T{}, ErrObliquePlane
	}

	// The camera is at the origin and its signed distance to the plane must be
	// strictly negative: zero means the plane passes through the camera, a
	// positive value means the normal points towards the camera.
	cameraDistance := float64(plane[3]) / normalLength
	if cameraDistance == 0 {
		return T{}, ErrObliquePlaneThroughCamera
	}
	if cameraDistance > 0 {
		return T{}, ErrObliquePlaneOrientation
	}

	// The construction assumes the OpenGL perspective convention where the
	// clip-space w component of a view-space point is -z.
	if mat[0][3] != 0 || mat[1][3] != 0 || mat[2][3] != -1 || mat[3][3] != 0 {
		return T{}, ErrObliqueProjection
	}
	if mat[0][0] == 0 || mat[1][1] == 0 || mat[3][2] == 0 {
		return T{}, ErrObliqueSingularMatrix
	}
	// With the w row fixed to (0, 0, -1, 0) the determinant reduces to the
	// 3x3 minor built from the columns 0, 1 and 3. This mirrors what
	// Determinant would report without depending on it existing in both
	// floating point variants.
	det := mat[0][0]*(mat[1][1]*mat[3][2]-mat[1][2]*mat[3][1]) -
		mat[0][1]*(mat[1][0]*mat[3][2]-mat[1][2]*mat[3][0]) +
		mat[0][2]*(mat[1][0]*mat[3][1]-mat[1][1]*mat[3][0])
	if det == 0 || !obliqueFinite(det) {
		return T{}, ErrObliqueSingularMatrix
	}

	// Corner point opposite to the clipping plane: the homogeneous
	// camera-space point that the original projection maps to the clip-space
	// corner (sgn(a), sgn(b), 1, 1).
	signX := obliqueSign(plane[0])
	signY := obliqueSign(plane[1])
	qx := (signX + mat[2][0]) / mat[0][0]
	qy := (signY + mat[2][1]) / mat[1][1]
	qz := float32(-1)
	qw := (1 + mat[2][2]) / mat[3][2]

	// The far corner has to lie on the visible side of the plane, otherwise
	// the frustum would be inverted or empty. A zero dot product is the
	// divisor of the plane scaling below and is just as unusable.
	dot := float64(plane[0])*float64(qx) +
		float64(plane[1])*float64(qy) +
		float64(plane[2])*float64(qz) +
		float64(plane[3])*float64(qw)
	if !obliqueFinite64(dot) || dot <= 0 {
		return T{}, ErrObliqueDegenerate
	}

	// Scale the plane so that the far corner maps exactly to the far depth
	// boundary, which keeps the far plane a valid clipping plane.
	scale := float32(2 / dot)
	if !obliqueFinite(scale) {
		return T{}, ErrObliqueDegenerate
	}

	result := *mat
	result[0][2] = plane[0] * scale
	result[1][2] = plane[1] * scale
	result[2][2] = plane[2]*scale + 1
	result[3][2] = plane[3] * scale

	for col := 0; col < 4; col++ {
		if !obliqueFinite(result[col][2]) {
			return T{}, ErrObliqueDegenerate
		}
	}

	return result, nil
}

// AssignObliqueNearPlane replaces the near clipping plane of mat with the given
// view-space plane and reports whether the projection could be built.
//
// It performs the same operation as ObliqueNearPlane but stores the result in
// mat. On error mat is left unchanged. See ObliqueNearPlane for the meaning of
// plane, the preserved fields and the returned errors.
func (mat *T) AssignObliqueNearPlane(plane *vec4.T) error {
	oblique, err := mat.ObliqueNearPlane(plane)
	if err != nil {
		return err
	}
	*mat = oblique
	return nil
}

// ObliqueNearPlane is the package-level form of (*T).ObliqueNearPlane. It
// returns a copy of proj whose near clipping plane is replaced by plane and
// leaves proj unchanged. See (*T).ObliqueNearPlane for details and errors.
func ObliqueNearPlane(proj *T, plane *vec4.T) (T, error) {
	return proj.ObliqueNearPlane(plane)
}
