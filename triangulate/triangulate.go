// Package triangulate contains functions for the triangulation of simple
// (non-self-intersecting) coplanar polygons in 3D space.
package triangulate

import (
	"errors"

	math "github.com/ungerik/go3d/fmath"
	"github.com/ungerik/go3d/vec3"
)

// Triangle contains the three indices of the original polygon vertices
// that form one triangle of the triangulation.
type Triangle [3]int

var (
	// ErrNotEnoughPoints is returned when a polygon has fewer than 3
	// non-degenerate vertices.
	ErrNotEnoughPoints = errors.New("triangulate: polygon has fewer than 3 points")

	// ErrZeroArea is returned when all vertices of a polygon are collinear
	// or coincident, so that the polygon has no area.
	ErrZeroArea = errors.New("triangulate: polygon has zero area")

	// ErrNonCoplanar is returned when the vertices do not lie in one plane.
	ErrNonCoplanar = errors.New("triangulate: polygon vertices are not coplanar")

	// ErrSelfIntersecting is returned when the edges of the polygon
	// intersect each other, including non-consecutive duplicate vertices.
	ErrSelfIntersecting = errors.New("triangulate: polygon is self-intersecting")
)

// epsilon is a relative tolerance. It is scaled with the size of the polygon
// so that the same relative precision is used regardless of the coordinate
// magnitude.
const epsilon = 1e-5

type point2 struct {
	x, y float32
}

// Polygon triangulates a simple, coplanar polygon into non-overlapping
// triangles. The vertices must be ordered along the polygon boundary,
// either clockwise or counter-clockwise. Concave (reflex) corners are
// supported. A vertex that repeats the first vertex to close the polygon,
// collinear intermediate vertices and very short ("near degenerate") edges
// are handled transparently.
//
// The returned triangles reference the indices of the vertices in the
// passed slice. Every triangle has the same winding order as the input
// polygon. Self-intersecting, non-coplanar or area-less polygons are
// rejected with one of the package's sentinel errors.
func Polygon(vertices []vec3.T) ([]Triangle, error) {
	if len(vertices) < 3 {
		return nil, ErrNotEnoughPoints
	}

	// Characteristic size of the polygon, used to scale tolerances.
	scale := float32(0)
	for i := 1; i < len(vertices); i++ {
		if d := vec3.SquareDistance(&vertices[i], &vertices[0]); d > scale {
			scale = d
		}
	}
	if scale == 0 {
		return nil, ErrZeroArea
	}
	scale = math.Sqrt(scale)
	eps := epsilon * scale
	epsArea := epsilon * scale * scale

	// Newell's method computes a robust "average" plane normal of the
	// polygon. Vertices are translated by the first vertex so that the
	// cross products do not lose precision for large coordinates.
	origin := vertices[0]
	var normal vec3.T
	for i := 0; i < len(vertices); i++ {
		a := vec3.Sub(&vertices[i], &origin)
		b := vec3.Sub(&vertices[(i+1)%len(vertices)], &origin)
		c := vec3.Cross(&a, &b)
		normal.Add(&c)
	}
	zeroNormal := normal.LengthSqr() <= epsArea*epsArea
	if !zeroNormal {
		normal.Normalize()

		// All vertices must lie in the plane defined by the first vertex
		// and the Newell normal.
		for i := range vertices {
			d := vec3.Sub(&vertices[i], &origin)
			if dist := math.Abs(vec3.Dot(&d, &normal)); dist > eps {
				return nil, ErrNonCoplanar
			}
		}
	} else {
		// No well-defined plane normal: fall back to the three most
		// spread-out vertices to define the candidate plane.
		normal = fallbackNormal(vertices, &origin, eps)
		if normal.LengthSqr() == 0 {
			return nil, ErrZeroArea
		}
		normal.Normalize()
		for i := range vertices {
			d := vec3.Sub(&vertices[i], &origin)
			if dist := math.Abs(vec3.Dot(&d, &normal)); dist > eps {
				return nil, ErrNonCoplanar
			}
		}
	}

	// Build an orthonormal basis (u, v, normal) of the plane so that the
	// 3D polygon can be solved as a 2D problem.
	var axis vec3.T
	smallest := normal[0]
	if math.Abs(normal[1]) < math.Abs(smallest) {
		smallest = normal[1]
	}
	if math.Abs(normal[2]) < math.Abs(smallest) {
		axis = vec3.UnitZ
	} else if math.Abs(normal[0]) <= math.Abs(normal[1]) {
		axis = vec3.UnitX
	} else {
		axis = vec3.UnitY
	}
	u := vec3.Cross(&axis, &normal)
	u.Normalize()
	v := vec3.Cross(&normal, &u)

	points := make([]point2, len(vertices))
	for i := range vertices {
		d := vec3.Sub(&vertices[i], &origin)
		points[i] = point2{vec3.Dot(&d, &u), vec3.Dot(&d, &v)}
	}

	// Remove duplicate vertices. A duplicate of the first vertex (the
	// common explicit polygon-closing point) is accepted, other duplicate
	// vertices make the polygon invalid.
	cleaned := make([]int, 0, len(points))
	for i := range points {
		duplicate := false
		for _, j := range cleaned {
			d := sub2(points[i], points[j])
			if d.lenSqr() <= eps*eps {
				duplicate = true
				if i == len(points)-1 && j == 0 {
					break // explicit closing point, simply drop it
				}
				return nil, ErrSelfIntersecting
			}
		}
		if !duplicate {
			cleaned = append(cleaned, i)
		}
	}
	if len(cleaned) < 3 {
		return nil, ErrNotEnoughPoints
	}

	// Self-intersection is checked before any zero-area decision because a
	// self-crossing polygon can have a Newell normal of zero (e.g. a
	// bowtie), and it must still be reported as self-intersecting.
	if hasSelfIntersection(points, cleaned, eps) {
		return nil, ErrSelfIntersecting
	}

	// Drop intermediate collinear vertices, they do not contribute to the
	// shape and would only complicate ear clipping.
	cleaned = removeCollinear(points, cleaned, eps)
	if len(cleaned) < 3 || math.Abs(signedArea2(points, cleaned)) <= epsArea {
		return nil, ErrZeroArea
	}

	// Counter-clockwise polygons are triangulated directly. Clockwise
	// polygons are reversed, the resulting indices are mapped back while
	// keeping the original winding order.
	ccw := signedArea2(points, cleaned) > 0
	order := make([]int, len(cleaned))
	if ccw {
		copy(order, cleaned)
	} else {
		for i, idx := range cleaned {
			order[len(cleaned)-1-i] = idx
		}
	}

	triangles, err := earClip(points, order, eps)
	if err != nil {
		return nil, err
	}

	if !ccw {
		// Restore the clockwise winding of the input polygon.
		for i := range triangles {
			triangles[i][0], triangles[i][2] = triangles[i][2], triangles[i][0]
		}
	}

	// Defense in depth: the triangles must cover the exact area of the
	// polygon without overlapping. All triangles share the winding of the
	// (now counter-clockwise) polygon, so their signed areas add up to the
	// signed area of the polygon.
	sum := float32(0)
	for _, t := range triangles {
		sum += signedArea2(points, t[:])
	}
	original := signedArea2(points, cleaned)
	if math.Abs(sum-original) > epsArea*float32(len(triangles)) {
		return nil, ErrSelfIntersecting
	}

	return triangles, nil
}

// fallbackNormal derives a plane normal from the three most spread-out
// vertices. It returns the zero vector when all vertices are collinear.
func fallbackNormal(vertices []vec3.T, origin *vec3.T, eps float32) vec3.T {
	// Find the pair of vertices with the largest mutual distance.
	var ia, ib int
	best := float32(0)
	for i := 0; i < len(vertices); i++ {
		for j := i + 1; j < len(vertices); j++ {
			if d := vec3.SquareDistance(&vertices[i], &vertices[j]); d > best {
				best = d
				ia, ib = i, j
			}
		}
	}
	if best <= eps*eps {
		return vec3.Zero
	}
	*origin = vertices[ia]
	dir := vec3.Sub(&vertices[ib], &vertices[ia])

	// Find the vertex furthest away from that line.
	var pivot vec3.T
	best = 0
	for i := range vertices {
		rel := vec3.Sub(&vertices[i], &vertices[ia])
		cross := vec3.Cross(&dir, &rel)
		if d := cross.LengthSqr(); d > best {
			best = d
			pivot = vertices[i]
		}
	}
	if best <= eps*eps*eps*eps {
		return vec3.Zero
	}
	other := vec3.Sub(&pivot, &vertices[ia])
	return vec3.Cross(&dir, &other)
}

// removeCollinear returns indices without vertices that lie on (or nearly on)
// the straight line between their two neighbors.
func removeCollinear(points []point2, indices []int, eps float32) []int {
	result := make([]int, len(indices))
	copy(result, indices)
	for len(result) >= 4 {
		removed := false
		for i := 0; i < len(result); i++ {
			prev := points[result[(i-1+len(result))%len(result)]]
			cur := points[result[i]]
			next := points[result[(i+1)%len(result)]]
			a := sub2(cur, prev)
			b := sub2(next, cur)
			if math.Abs(cross2(a, b)) <= eps*math.Sqrt(a.lenSqr()*b.lenSqr()) {
				result = append(result[:i], result[i+1:]...)
				removed = true
				break
			}
		}
		if !removed {
			break
		}
	}
	return result
}

// hasSelfIntersection reports whether any two non-adjacent edges intersect.
// Vertices lying on a non-adjacent edge are also treated as intersections.
func hasSelfIntersection(points []point2, indices []int, eps float32) bool {
	n := len(indices)
	for i := 0; i < n; i++ {
		a1 := points[indices[i]]
		a2 := points[indices[(i+1)%n]]
		for j := i + 1; j < n; j++ {
			if (j+1)%n == i || j == (i+1)%n {
				continue // adjacent edges share an endpoint
			}
			b1 := points[indices[j]]
			b2 := points[indices[(j+1)%n]]
			if segmentsIntersect(a1, a2, b1, b2, eps) {
				return true
			}
		}
	}
	return false
}

func segmentsIntersect(p1, p2, p3, p4 point2, eps float32) bool {
	d1 := orientation(p3, p4, p1)
	d2 := orientation(p3, p4, p2)
	d3 := orientation(p1, p2, p3)
	d4 := orientation(p1, p2, p4)

	// Proper crossing: the endpoints of each segment lie on opposite
	// sides of the other segment's line.
	if ((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps)) &&
		((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps)) {
		return true
	}

	// Collinear overlap of non-adjacent edges. The bounding-box check
	// excludes points that merely share a line without lying on the
	// other segment.
	if math.Abs(d1) <= eps && onSegment(p3, p4, p1, eps) {
		return true
	}
	if math.Abs(d2) <= eps && onSegment(p3, p4, p2, eps) {
		return true
	}
	if math.Abs(d3) <= eps && onSegment(p1, p2, p3, eps) {
		return true
	}
	if math.Abs(d4) <= eps && onSegment(p1, p2, p4, eps) {
		return true
	}
	return false
}

// orientation returns the signed cross product of (b-a) x (c-a).
func orientation(a, b, c point2) float32 {
	return cross2(sub2(b, a), sub2(c, a))
}

func onSegment(a, b, p point2, eps float32) bool {
	return p.x <= max2(a.x, b.x)+eps && p.x >= min2(a.x, b.x)-eps &&
		p.y <= max2(a.y, b.y)+eps && p.y >= min2(a.y, b.y)-eps
}

// earClip triangulates a counter-clockwise simple polygon given as 2D
// points through consecutive ear removal.
func earClip(points []point2, order []int, eps float32) ([]Triangle, error) {
	triangles := make([]Triangle, 0, len(order)-2)
	remaining := make([]int, len(order))
	copy(remaining, order)

	for len(remaining) > 3 {
		found := false
		for i := 0; i < len(remaining); i++ {
			prevIdx := remaining[(i-1+len(remaining))%len(remaining)]
			curIdx := remaining[i]
			nextIdx := remaining[(i+1)%len(remaining)]
			a := points[prevIdx]
			b := points[curIdx]
			c := points[nextIdx]

			// The vertex must be a convex (left) turn of the
			// counter-clockwise polygon, otherwise the ear would reach
			// outside of the polygon. The cross product is normalized by
			// the edge lengths so the test is scale-independent.
			turn := cross2(sub2(b, a), sub2(c, a))
			ref := math.Sqrt(sub2(b, a).lenSqr() * sub2(c, a).lenSqr())
			if ref == 0 || turn <= epsilon*ref {
				continue
			}

			// No other polygon vertex may lie inside the candidate ear.
			blocked := false
			for _, idx := range remaining {
				if idx == prevIdx || idx == curIdx || idx == nextIdx {
					continue
				}
				if pointInTriangle(points[idx], a, b, c) {
					blocked = true
					break
				}
			}
			if blocked {
				continue
			}

			triangles = append(triangles, Triangle{prevIdx, curIdx, nextIdx})
			remaining = append(remaining[:i], remaining[i+1:]...)
			found = true
			break
		}
		if !found {
			// A valid simple polygon always has at least two ears, so
			// getting here means the input was malformed in some way.
			return nil, ErrSelfIntersecting
		}
	}

	if len(remaining) != 3 {
		return nil, ErrSelfIntersecting
	}
	triangles = append(triangles, Triangle{remaining[0], remaining[1], remaining[2]})
	return triangles, nil
}

// pointInTriangle reports whether p is strictly inside the counter-clockwise
// triangle a-b-c. A point on an edge is not considered to be inside, so that
// a polygon vertex lying on the line of a candidate ear does not block the
// ear. Cross products are normalized by edge lengths to make the test
// independent of the coordinate scale.
func pointInTriangle(p, a, b, c point2) bool {
	left := func(x, y, z point2) bool {
		crs := cross2(sub2(y, x), sub2(z, x))
		ref := math.Sqrt(sub2(y, x).lenSqr() * sub2(z, x).lenSqr())
		return ref > 0 && crs > epsilon*ref
	}
	// The third side is non-strict: a remaining polygon vertex can be
	// collinear with the edge opposite the ear tip.
	third := cross2(sub2(a, c), sub2(p, c))
	ref3 := math.Sqrt(sub2(a, c).lenSqr() * sub2(p, c).lenSqr())
	onOrLeftOfThird := ref3 == 0 || third >= -epsilon*ref3
	return left(a, b, p) && left(b, c, p) && onOrLeftOfThird
}

func signedArea2(points []point2, indices []int) float32 {
	area := float32(0)
	for i, idx := range indices {
		next := indices[(i+1)%len(indices)]
		area += points[idx].x*points[next].y - points[next].x*points[idx].y
	}
	return area * 0.5
}

func sub2(a, b point2) point2 {
	return point2{a.x - b.x, a.y - b.y}
}

func cross2(a, b point2) float32 {
	return a.x*b.y - a.y*b.x
}

func (p point2) lenSqr() float32 {
	return p.x*p.x + p.y*p.y
}

func min2(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}

func max2(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}
