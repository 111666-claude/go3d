// Package meshsection extracts the intersection of a triangle mesh with an
// oriented plane as connected polylines (open chains and closed loops).
//
// Intersection points on edges shared by two triangles are merged, so the
// resulting sections follow the mesh topology without duplicated points or
// broken segments. The points of the sections are 3D coordinates lying on
// the cutting plane.
package meshsection

import (
	"math"
	"sort"

	vec3 "github.com/ungerik/go3d/float64/vec3"
)

// DefaultEpsilon is the default tolerance used to classify vertices as
// lying on the cutting plane and to merge intersection points.
const DefaultEpsilon = 1e-9

// collinearTolerance is the sine of the maximum angle between two
// consecutive segments for them to be considered one straight line.
const collinearTolerance = 1e-12

// Plane describes an oriented plane by its normal and offset:
// Dot(Normal, X) = D. Normal does not need to be of unit length, it is
// normalized internally.
type Plane struct {
	Normal vec3.T
	D      float64
}

// Section is one connected component of a mesh/plane intersection.
// Points holds the 3D coordinates of the polyline in topological order.
// Closed is true when the polyline forms a loop, i.e. the last point
// connects back to the first one (the first point is not repeated at the
// end of Points).
type Section struct {
	Points []vec3.T
	Closed bool
}

// Intersect returns the sections of the triangle mesh defined by vertices
// and indices (triples of vertex indices) with the plane, using
// DefaultEpsilon as tolerance. See IntersectEps.
func Intersect(vertices []vec3.T, indices []int, plane Plane) []Section {
	return IntersectEps(vertices, indices, plane, DefaultEpsilon)
}

// IntersectEps returns the sections of the triangle mesh defined by
// vertices and indices (triples of vertex indices) with the plane.
//
// Vertices with an absolute signed distance to the plane of at most
// epsilon are treated as lying on the plane, and intersection points
// closer than epsilon are merged into one. This handles the plane passing
// exactly through vertices or along edges as well as duplicated vertices
// on shared triangle edges.
//
// Degenerate triangles (repeated indices) are ignored. Collinear points
// on a straight run of a section (for example where the diagonals of
// triangulated faces cross the plane) are removed, so a section only
// contains its corners. The result is deterministic: sections and their
// points are emitted in a stable order that does not depend on map
// iteration or floating point noise below epsilon. Non-closed meshes
// produce open sections, every isolated part of the intersection produces
// its own section.
func IntersectEps(vertices []vec3.T, indices []int, plane Plane, epsilon float64) []Section {
	if epsilon <= 0 {
		epsilon = DefaultEpsilon
	}
	n := plane.Normal
	l := n.Length()
	if l == 0 {
		return nil
	}
	invL := 1 / l
	n.Scale(invL)
	d := plane.D * invL

	sdist := make([]float64, len(vertices))
	for i := range vertices {
		sdist[i] = vec3.Dot(&n, &vertices[i]) - d
	}
	onPlane := func(s float64) bool {
		return s >= -epsilon && s <= epsilon
	}

	merger := newPointMerger(epsilon)
	adjacency := make(map[int][]int)
	seenSegment := make(map[[2]int]struct{})
	addSegment := func(a, b int) {
		if a == b {
			return
		}
		key := [2]int{a, b}
		if a > b {
			key = [2]int{b, a}
		}
		if _, ok := seenSegment[key]; ok {
			return
		}
		seenSegment[key] = struct{}{}
		adjacency[key[0]] = append(adjacency[key[0]], key[1])
		adjacency[key[1]] = append(adjacency[key[1]], key[0])
	}

	for t := 0; t+2 < len(indices); t += 3 {
		v := [3]int{indices[t], indices[t+1], indices[t+2]}
		if v[0] == v[1] || v[1] == v[2] || v[2] == v[0] {
			continue // degenerate triangle
		}
		var ids []int
		addPoint := func(p vec3.T) {
			id := merger.add(p)
			for _, existing := range ids {
				if existing == id {
					return
				}
			}
			ids = append(ids, id)
		}
		for e := 0; e < 3; e++ {
			a, b := v[e], v[(e+1)%3]
			sa, sb := sdist[a], sdist[b]
			onA, onB := onPlane(sa), onPlane(sb)
			switch {
			case onA && onB:
				// Edge lies in the plane: it is part of the contour.
				addPoint(vertices[a])
				addPoint(vertices[b])
			case onA:
				addPoint(vertices[a])
			case onB:
				addPoint(vertices[b])
			case (sa < 0) != (sb < 0):
				// Edge crosses the plane.
				addPoint(vec3.Interpolate(&vertices[a], &vertices[b], sa/(sa-sb)))
			}
		}
		switch len(ids) {
		case 2:
			addSegment(ids[0], ids[1])
		case 3:
			// Triangle lies entirely in the plane: its boundary edges
			// are part of the contour.
			addSegment(ids[0], ids[1])
			addSegment(ids[1], ids[2])
			addSegment(ids[2], ids[0])
		}
	}

	return extractSections(merger.points, adjacency)
}

// pointMerger merges points that are closer than eps using a uniform
// spatial hash grid with cell size eps.
type pointMerger struct {
	eps    float64
	inv    float64
	points []vec3.T
	grid   map[[3]int64][]int
}

func newPointMerger(eps float64) *pointMerger {
	return &pointMerger{
		eps:  eps,
		inv:  1 / eps,
		grid: make(map[[3]int64][]int),
	}
}

func (m *pointMerger) key(p vec3.T) [3]int64 {
	return [3]int64{
		int64(math.Floor(float64(p[0]) * float64(m.inv))),
		int64(math.Floor(float64(p[1]) * float64(m.inv))),
		int64(math.Floor(float64(p[2]) * float64(m.inv))),
	}
}

// add returns the index of an existing point within eps of p, or appends
// p and returns its new index.
func (m *pointMerger) add(p vec3.T) int {
	k := m.key(p)
	for dx := int64(-1); dx <= 1; dx++ {
		for dy := int64(-1); dy <= 1; dy++ {
			for dz := int64(-1); dz <= 1; dz++ {
				for _, id := range m.grid[[3]int64{k[0] + dx, k[1] + dy, k[2] + dz}] {
					if vec3.Distance(&m.points[id], &p) <= m.eps {
						return id
					}
				}
			}
		}
	}
	id := len(m.points)
	m.points = append(m.points, p)
	m.grid[k] = append(m.grid[k], id)
	return id
}

// extractSections chains the segments described by adjacency into open
// polylines and closed loops. The traversal is deterministic: points are
// visited in increasing index order and each walk always follows the
// unused neighbor with the smallest index.
func extractSections(points []vec3.T, adjacency map[int][]int) []Section {
	if len(adjacency) == 0 {
		return nil
	}
	for id := range adjacency {
		sort.Ints(adjacency[id])
	}
	ids := make([]int, 0, len(adjacency))
	for id := range adjacency {
		ids = append(ids, id)
	}
	sort.Ints(ids)

	used := make(map[[2]int]struct{})
	edgeKey := func(a, b int) [2]int {
		if a > b {
			a, b = b, a
		}
		return [2]int{a, b}
	}
	hasUnusedEdge := func(id int) bool {
		for _, nb := range adjacency[id] {
			if _, ok := used[edgeKey(id, nb)]; !ok {
				return true
			}
		}
		return false
	}
	walk := func(start int) []int {
		chain := []int{start}
		cur := start
		for {
			next := -1
			for _, nb := range adjacency[cur] {
				if _, ok := used[edgeKey(cur, nb)]; !ok {
					next = nb
					break
				}
			}
			if next < 0 {
				break
			}
			used[edgeKey(cur, next)] = struct{}{}
			chain = append(chain, next)
			cur = next
		}
		return chain
	}
	emit := func(chain []int) Section {
		closed := len(chain) > 2 && chain[len(chain)-1] == chain[0]
		if closed {
			chain = chain[:len(chain)-1]
		}
		section := Section{Points: make([]vec3.T, len(chain)), Closed: closed}
		for i, id := range chain {
			section.Points[i] = points[id]
		}
		section.Points = simplifyCollinear(section.Points, closed)
		return section
	}

	var sections []Section
	// Open chains first: start at vertices of odd degree (endpoints).
	for _, id := range ids {
		if len(adjacency[id])%2 == 1 && hasUnusedEdge(id) {
			sections = append(sections, emit(walk(id)))
		}
	}
	// Remaining edges form closed loops.
	for _, id := range ids {
		if hasUnusedEdge(id) {
			sections = append(sections, emit(walk(id)))
		}
	}
	return sections
}

// simplifyCollinear removes interior points that lie on the straight line
// between their neighbors (within collinearTolerance). For closed loops
// the wrap-around pairs are considered as well. Closed loops keep at
// least 3 points, open chains at least 2.
func simplifyCollinear(points []vec3.T, closed bool) []vec3.T {
	minPoints := 2
	if closed {
		minPoints = 3
	}
	for len(points) > minPoints {
		n := len(points)
		kept := make([]vec3.T, 0, n)
		removed := false
		for i := 0; i < n; i++ {
			if i == 0 && !closed {
				kept = append(kept, points[i])
				continue
			}
			if i == n-1 && !closed {
				kept = append(kept, points[i])
				continue
			}
			prev := &points[(i-1+n)%n]
			next := &points[(i+1)%n]
			a := vec3.Sub(&points[i], prev)
			b := vec3.Sub(next, &points[i])
			cross := vec3.Cross(&a, &b)
			if vec3.Dot(&a, &b) > 0 && cross.Length() <= collinearTolerance*a.Length()*b.Length() {
				removed = true
				continue
			}
			kept = append(kept, points[i])
		}
		points = kept
		if !removed {
			break
		}
	}
	return points
}
