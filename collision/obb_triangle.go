// Package collision provides collision detection between geometric
// primitives such as oriented boxes, triangles and spheres.
package collision

import (
	"errors"
	stdmath "math"

	math "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
)

const (
	// epsilon guards candidate axes that are too short to be meaningful,
	// e.g. the normal of a degenerate triangle.
	epsilon = 1e-6

	// relativeTolerance scales the contact tolerance with the magnitude of
	// the projection values, so that a box and a triangle that merely touch
	// are still reported as a contact after floating point rounding.
	relativeTolerance = 1e-5
)

// Errors returned by IntersectOBBTriangle for invalid input.
// A valid box and triangle that do not overlap are not an error.
var (
	// ErrOBBCenter reports a box center with non-finite components.
	ErrOBBCenter = errors.New("collision: OBB center must be finite")

	// ErrOBBAxes reports an axis with non-finite components or zero length.
	ErrOBBAxes = errors.New("collision: OBB axes must be finite and non-zero")

	// ErrOBBHalfSizes reports half sizes with non-finite or negative components.
	ErrOBBHalfSizes = errors.New("collision: OBB half sizes must be finite and not negative")

	// ErrTriangleVertex reports a triangle vertex with non-finite components.
	ErrTriangleVertex = errors.New("collision: triangle vertices must be finite")

	// ErrOBBTriangle reports a result that could not be represented as a
	// finite penetration depth, e.g. because the input magnitudes overflow.
	ErrOBBTriangle = errors.New("collision: OBB triangle intersection is not finite")
)

// OBBTriangleHit describes the overlap of an oriented box and a triangle.
type OBBTriangleHit struct {
	// Hit reports whether the box and the triangle overlap or touch.
	Hit bool

	// Axis is the unit direction of least overlap, pointing from the box
	// center towards the triangle. Moving the box by -Axis*Depth (or the
	// triangle by +Axis*Depth) separates the two. It is zero if Hit is false.
	Axis vec3.T

	// Depth is the penetration depth along Axis. It is zero for a contact
	// where an edge or a vertex of one primitive exactly touches a face of
	// the other, and zero if Hit is false.
	Depth float32
}

func obbFinite(x float32) bool {
	f := float64(x)
	return !stdmath.IsNaN(f) && !stdmath.IsInf(f, 0)
}

func obbFiniteVec3(v *vec3.T) bool {
	return obbFinite(v[0]) && obbFinite(v[1]) && obbFinite(v[2])
}

func obbAbsDot(a, b *vec3.T) float32 {
	d := vec3.Dot(a, b)
	if d < 0 {
		return -d
	}
	return d
}

// IntersectOBBTriangle tests a finite triangle for overlap with an oriented
// box, using the separating axis theorem. Unlike an axis aligned bounding box
// test, it stays exact for a box rotated relative to the triangle and does not
// report a false overlap when only the bounding volumes touch.
//
// The box is given by its center, three orthogonal axes and its half sizes
// measured along those axes. Non-uniform box scales are supported through the
// per-axis half sizes. The axes do not have to be unit length; their length is
// folded into the corresponding half size, so the described box is unchanged.
// The axes must be mutually orthogonal.
//
// The triangle (a, b, c) is treated as a finite, filled surface, so contacts
// with its interior, its edges and its vertices are all detected. A triangle
// that is degenerate because its vertices are collinear or identical is
// handled as a segment or a point respectively. A box with a zero half size on
// one or more axes is handled as a degenerate box.
//
// Contact semantics: geometry that exactly touches is reported as Hit true
// with a penetration Depth of zero. That includes an edge or vertex of one
// primitive lying exactly on a face of the other. A small relative tolerance
// absorbs the rounding of the projection arithmetic, so results for float32
// and float64 input agree within that tolerance.
//
// On a hit the returned Axis is the candidate axis with the least overlap and
// Depth is the overlap along it. On a miss the zero value is returned and the
// error is nil. The candidate axes are the three box axes, the triangle normal
// and the nine cross products of a box axis with a triangle edge; this set is
// complete for a box and a triangle, so a reported miss is exact.
//
// Invalid input is reported through ErrOBBCenter, ErrOBBAxes,
// ErrOBBHalfSizes and ErrTriangleVertex. ErrOBBTriangle reports a penetration
// depth that overflowed.
func IntersectOBBTriangle(center *vec3.T, axes *[3]vec3.T, halfSizes *vec3.T, a, b, c *vec3.T) (OBBTriangleHit, error) {
	var miss OBBTriangleHit

	if !obbFiniteVec3(center) {
		return miss, ErrOBBCenter
	}
	for i := 0; i < 3; i++ {
		if !obbFiniteVec3(&axes[i]) || axes[i].LengthSqr() == 0 {
			return miss, ErrOBBAxes
		}
	}
	if !obbFiniteVec3(halfSizes) ||
		halfSizes[0] < 0 || halfSizes[1] < 0 || halfSizes[2] < 0 {
		return miss, ErrOBBHalfSizes
	}
	if !obbFiniteVec3(a) || !obbFiniteVec3(b) || !obbFiniteVec3(c) {
		return miss, ErrTriangleVertex
	}

	// Work with unit box axes and fold the axis lengths into the half sizes,
	// so that non-unit axes describe the same box.
	var unit [3]vec3.T
	var half [3]float32
	for i := 0; i < 3; i++ {
		length := axes[i].Length()
		if !obbFinite(length) {
			// The axis components were finite but their length overflowed.
			return miss, ErrOBBAxes
		}
		unit[i] = axes[i].Scaled(1 / length)
		half[i] = halfSizes[i] * length
		if !obbFinite(half[i]) {
			return miss, ErrOBBHalfSizes
		}
	}

	// Triangle vertices relative to the box center. The box is centered at
	// the origin in this frame.
	pa := vec3.Sub(a, center)
	pb := vec3.Sub(b, center)
	pc := vec3.Sub(c, center)

	bestPenetration := float32(stdmath.Inf(1))
	bestAxis := vec3.Zero
	bestMid := float32(0)
	found := false

	// testAxis projects both primitives onto axis. It returns false as soon
	// as a separating axis is found and otherwise records the axis with the
	// least overlap.
	testAxis := func(axis vec3.T) bool {
		lengthSqr := axis.LengthSqr()
		if lengthSqr <= epsilon*epsilon {
			// A zero candidate axis can not separate.
			return true
		}
		axis.Scale(1 / math.Sqrt(lengthSqr))

		boxRadius := half[0]*obbAbsDot(&unit[0], &axis) +
			half[1]*obbAbsDot(&unit[1], &axis) +
			half[2]*obbAbsDot(&unit[2], &axis)

		da := vec3.Dot(&pa, &axis)
		db := vec3.Dot(&pb, &axis)
		dc := vec3.Dot(&pc, &axis)
		minProj, maxProj := da, da
		if db < minProj {
			minProj = db
		}
		if dc < minProj {
			minProj = dc
		}
		if db > maxProj {
			maxProj = db
		}
		if dc > maxProj {
			maxProj = dc
		}

		triRadius := (maxProj - minProj) * 0.5
		triMid := (maxProj + minProj) * 0.5
		penetration := boxRadius + triRadius - math.Abs(triMid)

		tolerance := relativeTolerance * (1 + boxRadius + triRadius + math.Abs(triMid))
		if penetration < -tolerance {
			return false
		}
		if !found || penetration < bestPenetration {
			found = true
			bestPenetration = penetration
			bestAxis = axis
			bestMid = triMid
		}
		return true
	}

	// Box face normals.
	for i := 0; i < 3; i++ {
		if !testAxis(unit[i]) {
			return miss, nil
		}
	}

	edgeAB := vec3.Sub(&pb, &pa)
	edgeBC := vec3.Sub(&pc, &pb)
	edgeCA := vec3.Sub(&pa, &pc)

	// Triangle face normal.
	if !testAxis(vec3.Cross(&edgeAB, &edgeBC)) {
		return miss, nil
	}

	// Cross products of box axes and triangle edges cover all edge-edge
	// separating axes. For a degenerate triangle most of these are zero and
	// skipped, which reduces the test to a segment or point against the box.
	edges := [3]vec3.T{edgeAB, edgeBC, edgeCA}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if !testAxis(vec3.Cross(&unit[i], &edges[j])) {
				return miss, nil
			}
		}
	}

	if !found || !obbFinite(bestPenetration) {
		return miss, ErrOBBTriangle
	}

	// Orient the axis from the box towards the triangle, so the separating
	// translation is -Axis*Depth for the box.
	if bestMid < 0 {
		bestAxis.Invert()
	}

	depth := bestPenetration
	if depth < 0 {
		// A touching contact may round to a tiny negative penetration.
		depth = 0
	}

	return OBBTriangleHit{
		Hit:   true,
		Axis:  bestAxis,
		Depth: depth,
	}, nil
}
