// Package mesh3 provides volume and volume centroid queries for closed
// 3D triangle meshes.
//
// A mesh is given as a slice of vertices and a slice of triangles that index
// into the vertices. A triangle (i, j, k) is oriented counter-clockwise when
// seen from outside the mesh, so its normal points away from the enclosed
// volume. Vertices shared by adjacent triangles must be referenced by the same
// index; the queries do not weld coincident vertices.
package mesh3

import (
	"errors"
	"fmt"
	"math"

	"github.com/ungerik/go3d/vec3"
)

// Errors returned by Volume for invalid or non-closed meshes.
var (
	// ErrNoVertices reports a mesh without vertices.
	ErrNoVertices = errors.New("mesh3: mesh has no vertices")

	// ErrNoTriangles reports a mesh without triangles.
	ErrNoTriangles = errors.New("mesh3: mesh has no triangles")

	// ErrVertexNotFinite reports a vertex with a NaN or infinite component.
	ErrVertexNotFinite = errors.New("mesh3: vertex coordinate is not finite")

	// ErrVertexIndex reports a triangle index outside the vertex slice.
	ErrVertexIndex = errors.New("mesh3: triangle vertex index out of range")

	// ErrDegenerateTriangle reports a triangle with repeated indices or zero area.
	ErrDegenerateTriangle = errors.New("mesh3: triangle is degenerate")

	// ErrOpenEdge reports an edge that belongs to only one triangle, so the
	// mesh is not closed.
	ErrOpenEdge = errors.New("mesh3: mesh has an open edge")

	// ErrNonManifoldEdge reports an edge shared by more than two triangles.
	ErrNonManifoldEdge = errors.New("mesh3: mesh has a non-manifold edge")

	// ErrInconsistentWinding reports adjacent triangles that traverse their
	// shared edge in the same direction.
	ErrInconsistentWinding = errors.New("mesh3: adjacent triangles have inconsistent winding")

	// ErrZeroVolume reports a closed mesh whose signed volume is zero or is
	// numerically indistinguishable from zero. The volume centroid is then
	// undefined or unreliable, so no centroid is returned.
	ErrZeroVolume = errors.New("mesh3: closed mesh has zero or numerically zero volume")

	// ErrNonFiniteResult reports a computation that overflowed to NaN or infinity.
	ErrNonFiniteResult = errors.New("mesh3: computed volume or centroid is not finite")
)

// VolumeResult holds the volume properties of a closed triangle mesh.
type VolumeResult struct {
	// SignedVolume is positive for counter-clockwise (outward) winding and
	// negative for reversed winding.
	SignedVolume float64

	// Volume is the absolute value of SignedVolume.
	Volume float64

	// Centroid is the volume centroid in the same coordinate space as the
	// vertices. It is the centroid of the enclosed solid, not the average of
	// the vertices, so it does not move when a surface region is subdivided
	// more densely than the rest of the mesh.
	Centroid vec3.T
}

// degenerateAreaEpsilon is the relative sine threshold below which a triangle
// is considered to have zero area. The area is compared as
// |ab x ac|^2 <= eps^2 * |ab|^2 * |ac|^2, which makes the test independent of
// the triangle's size.
const degenerateAreaEpsilon = 1e-12

// zeroVolumeEpsilon is the threshold below which the signed volume is treated
// as numerically zero. It is relative to the sum of the absolute tetrahedron
// volumes, so it scales with the mesh and detects cancellation instead of
// rejecting legitimately small meshes.
const zeroVolumeEpsilon = 1e-12

type edgeInfo struct {
	a, b      int
	count     int
	direction int
}

func finite(x float32) bool {
	return finite64(float64(x))
}

func finite64(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

func vertex64(v *vec3.T) [3]float64 {
	return [3]float64{float64(v[0]), float64(v[1]), float64(v[2])}
}

func sub64(a, b [3]float64) [3]float64 {
	return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]}
}

func cross64(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func dot64(a, b [3]float64) float64 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

func lengthSqr64(a [3]float64) float64 {
	return dot64(a, a)
}

// Volume validates a closed triangle mesh and returns its signed volume,
// absolute volume and volume centroid.
//
// The float32 vertices are converted to float64 for the computation, so a
// mesh that fits into float32 gets the same precision as the float64 version
// of this function.
//
// The signed volume is computed from the divergence theorem as the sum of the
// signed volumes of tetrahedra formed by the triangles and a reference point.
// The reference point is the average of the vertices; it cancels out of the
// result, but keeping it near the mesh improves precision for meshes that are
// far from the origin. The centroid is the volume-weighted average of the
// tetrahedron centroids, so it is the centroid of the enclosed solid and is
// independent of how densely the surface is triangulated.
//
// Translating all vertices translates the centroid by the same amount and
// leaves both volumes unchanged. Reversing the winding of every triangle
// negates SignedVolume, leaves Volume and Centroid unchanged.
//
// The mesh must be closed and consistently oriented: every edge must be shared
// by exactly two triangles, traversed in opposite directions. Volume rejects
// non-finite vertices (ErrVertexNotFinite), out-of-range indices
// (ErrVertexIndex), zero-area or repeated-index triangles
// (ErrDegenerateTriangle), open edges (ErrOpenEdge), edges shared by more than
// two triangles (ErrNonManifoldEdge) and same-direction shared edges
// (ErrInconsistentWinding). A closed mesh whose volume is zero or numerically
// zero is rejected with ErrZeroVolume rather than returning an arbitrary
// centroid. Empty input is reported through ErrNoVertices and ErrNoTriangles.
func Volume(vertices []vec3.T, triangles [][3]int) (VolumeResult, error) {
	var invalid VolumeResult

	if len(vertices) == 0 {
		return invalid, ErrNoVertices
	}
	if len(triangles) == 0 {
		return invalid, ErrNoTriangles
	}

	// Check the vertices and compute a reference point near the mesh.
	var ref [3]float64
	for i := range vertices {
		v := &vertices[i]
		for k := 0; k < 3; k++ {
			if !finite(v[k]) {
				return invalid, fmt.Errorf("%w: vertex %d", ErrVertexNotFinite, i)
			}
			ref[k] += float64(v[k])
		}
	}
	scale := 1.0 / float64(len(vertices))
	ref[0] *= scale
	ref[1] *= scale
	ref[2] *= scale

	// Validate indices and triangles, and collect the undirected edges.
	// Edge records are kept in first-seen order so that topology errors are
	// reported deterministically.
	edgeIndex := make(map[[2]int]int, len(triangles)*3)
	edges := make([]edgeInfo, 0, len(triangles)*3)
	for ti := range triangles {
		tri := &triangles[ti]
		for k := 0; k < 3; k++ {
			if tri[k] < 0 || tri[k] >= len(vertices) {
				return invalid, fmt.Errorf("%w: triangle %d index %d", ErrVertexIndex, ti, tri[k])
			}
		}
		if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
			return invalid, fmt.Errorf("%w: triangle %d repeats a vertex", ErrDegenerateTriangle, ti)
		}

		a := vertex64(&vertices[tri[0]])
		b := vertex64(&vertices[tri[1]])
		c := vertex64(&vertices[tri[2]])
		ab := sub64(b, a)
		ac := sub64(c, a)
		abLenSqr := lengthSqr64(ab)
		acLenSqr := lengthSqr64(ac)
		crossLenSqr := lengthSqr64(cross64(ab, ac))
		if abLenSqr == 0 || acLenSqr == 0 ||
			crossLenSqr <= degenerateAreaEpsilon*degenerateAreaEpsilon*abLenSqr*acLenSqr {
			return invalid, fmt.Errorf("%w: triangle %d has zero area", ErrDegenerateTriangle, ti)
		}

		for k := 0; k < 3; k++ {
			from := tri[k]
			to := tri[(k+1)%3]
			lo, hi := from, to
			if lo > hi {
				lo, hi = hi, lo
			}
			key := [2]int{lo, hi}
			idx, ok := edgeIndex[key]
			if !ok {
				idx = len(edges)
				edgeIndex[key] = idx
				edges = append(edges, edgeInfo{a: lo, b: hi})
			}
			edges[idx].count++
			if from == lo {
				edges[idx].direction++
			} else {
				edges[idx].direction--
			}
		}
	}

	for i := range edges {
		e := &edges[i]
		switch {
		case e.count > 2:
			return invalid, fmt.Errorf("%w: edge %d-%d is shared by %d triangles", ErrNonManifoldEdge, e.a, e.b, e.count)
		case e.count == 1:
			return invalid, fmt.Errorf("%w: edge %d-%d belongs to only one triangle", ErrOpenEdge, e.a, e.b)
		case e.direction != 0:
			return invalid, fmt.Errorf("%w: edge %d-%d is traversed twice in the same direction", ErrInconsistentWinding, e.a, e.b)
		}
	}

	// Sum the signed tetrahedron volumes and their centroids relative to ref.
	var sumV, sumAbsV float64
	var sumC [3]float64
	for ti := range triangles {
		tri := &triangles[ti]
		a := sub64(vertex64(&vertices[tri[0]]), ref)
		b := sub64(vertex64(&vertices[tri[1]]), ref)
		c := sub64(vertex64(&vertices[tri[2]]), ref)

		v := dot64(a, cross64(b, c)) / 6
		sumV += v
		sumAbsV += math.Abs(v)

		// The centroid of tetrahedron (ref, a, b, c) relative to ref is
		// (a+b+c)/4.
		sumC[0] += v * (a[0] + b[0] + c[0]) / 4
		sumC[1] += v * (a[1] + b[1] + c[1]) / 4
		sumC[2] += v * (a[2] + b[2] + c[2]) / 4
	}

	if !finite64(sumV) || !finite64(sumAbsV) {
		return invalid, ErrNonFiniteResult
	}
	if sumAbsV == 0 || math.Abs(sumV) <= zeroVolumeEpsilon*sumAbsV {
		return invalid, ErrZeroVolume
	}

	centroid := vec3.T{
		float32(ref[0] + sumC[0]/sumV),
		float32(ref[1] + sumC[1]/sumV),
		float32(ref[2] + sumC[2]/sumV),
	}
	if !finite(centroid[0]) || !finite(centroid[1]) || !finite(centroid[2]) {
		return invalid, ErrNonFiniteResult
	}

	return VolumeResult{
		SignedVolume: sumV,
		Volume:       math.Abs(sumV),
		Centroid:     centroid,
	}, nil
}
