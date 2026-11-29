package vec3

import (
	"errors"
)

// hullEpsilon is the default tolerance factor.
// It is scaled by the coordinate extent of the input point set,
// so the same relative tolerance can be used with float32 and float64.
const hullEpsilon = 1e-6

var (
	// ErrHullTooFewPoints is returned when the de-duplicated input does not
	// contain enough distinct points to span a 3D hull.
	ErrHullTooFewPoints = errors.New("vec3: convex hull requires at least 4 distinct points")
	// ErrHullCollinear is returned when all distinct input points are collinear.
	ErrHullCollinear = errors.New("vec3: convex hull cannot be built from collinear points")
	// ErrHullCoplanar is returned when all distinct input points are coplanar.
	ErrHullCoplanar = errors.New("vec3: convex hull cannot be built from coplanar points")
)

// Face is one oriented triangle of a convex hull surface.
// The three values are indices into the original point slice passed to
// ConvexHull. The vertices are ordered counter-clockwise when viewed from
// outside of the hull, so Cross(p[b]-p[a], p[c]-p[a]) points outward.
type Face [3]int

// Hull is the convex hull of a 3D point set: the minimal set of oriented
// triangular surface faces such that every input point is inside the hull
// or on its boundary.
type Hull struct {
	faces   []Face
	epsilon float32
}

// Faces returns the outward oriented triangular faces of the hull.
// Only points on the hull surface are referenced; duplicate and interior
// input points never appear in a face. The order of faces and the cyclic
// order of the three indices of a face are not guaranteed to be stable,
// different but equivalent representations of the same hull may be
// returned for differently ordered input points.
func (hull *Hull) Faces() []Face {
	return hull.faces
}

// Epsilon returns the absolute tolerance that was used to build the hull.
func (hull *Hull) Epsilon() float32 {
	return hull.epsilon
}

// FaceNormal returns the outward oriented normal of the face with the
// given index. The returned vector is not normalized, use its Normalized()
// method to get a unit normal.
func (hull *Hull) FaceNormal(faceIndex int, points *[]T) T {
	face := &hull.faces[faceIndex]
	a := &(*points)[face[0]]
	b := &(*points)[face[1]]
	c := &(*points)[face[2]]
	ab := Sub(b, a)
	ac := Sub(c, a)
	return Cross(&ab, &ac)
}

// Volume returns the volume enclosed by the hull. It is computed from the
// signed tetrahedra between the origin and every hull face, so the face
// orientation has to be consistently outward as produced by ConvexHull.
func (hull *Hull) Volume(points *[]T) float32 {
	var volume float32
	for i := range hull.faces {
		face := &hull.faces[i]
		a := &(*points)[face[0]]
		b := &(*points)[face[1]]
		c := &(*points)[face[2]]
		ab := Sub(b, a)
		ac := Sub(c, a)
		cross := Cross(&ab, &ac)
		volume += Dot(&cross, a)
	}
	if volume < 0 {
		volume = -volume
	}
	return volume / 6
}

// ContainsPoint reports whether p is inside the hull or on its boundary,
// within the tolerance used to build the hull. An outward oriented face
// divides space into the negative (interior) and positive (exterior)
// half-space, so p is outside the hull if it is on the positive side of
// any face by more than epsilon.
func (hull *Hull) ContainsPoint(p *T, points *[]T) bool {
	eps := hull.epsilon
	for i := range hull.faces {
		face := &hull.faces[i]
		a := &(*points)[face[0]]
		b := &(*points)[face[1]]
		c := &(*points)[face[2]]
		ab := Sub(b, a)
		ac := Sub(c, a)
		normal := Cross(&ab, &ac)
		ap := Sub(p, a)
		length := normal.Length()
		if length == 0 {
			continue
		}
		// Normalized signed point-to-plane distance.
		if Dot(&normal, &ap)/length > eps {
			return false
		}
	}
	return true
}

// ConvexHull builds the convex hull of the given 3D point set with a
// default tolerance derived from the coordinate extent of the points.
// See ConvexHullEpsilon for details.
func ConvexHull(points []T) (*Hull, error) {
	return ConvexHullEpsilon(points, 0)
}

// ConvexHullEpsilon builds the convex hull of the given 3D point set.
//
// Points closer together than epsilon are treated as duplicates, and
// points within epsilon of a hull plane are treated as lying on that
// plane. Consequently collinear, coplanar and nearly degenerate input is
// detected instead of producing zero-area faces or NaN normals. A value
// of epsilon <= 0 selects a default of hullEpsilon times the largest
// coordinate extent of the input, which keeps the relative tolerance
// comparable between float32 and float64 input.
//
// The faces of the returned hull reference indices of the original
// points slice. Duplicate and interior points do not produce extra
// faces. ErrHullTooFewPoints, ErrHullCollinear or ErrHullCoplanar is
// returned for input that does not span a 3D volume.
func ConvexHullEpsilon(points []T, epsilon float32) (*Hull, error) {
	if len(points) < 4 {
		return nil, ErrHullTooFewPoints
	}

	// Scale the tolerance by the coordinate extent instead of a fixed
	// value so that hulls of any size use the same relative precision.
	min := points[0]
	max := points[0]
	for i := 1; i < len(points); i++ {
		p := &points[i]
		for axis := 0; axis < 3; axis++ {
			if p[axis] < min[axis] {
				min[axis] = p[axis]
			}
			if p[axis] > max[axis] {
				max[axis] = p[axis]
			}
		}
	}
	extent := max[0] - min[0]
	for axis := 1; axis < 3; axis++ {
		if e := max[axis] - min[axis]; e > extent {
			extent = e
		}
	}
	if extent == 0 {
		return nil, ErrHullTooFewPoints
	}
	if epsilon <= 0 {
		epsilon = hullEpsilon * extent
	}
	epsSqr := epsilon * epsilon

	// De-duplicate: every distinct point keeps the index of its first
	// occurrence in the input, which is what the hull faces will reference.
	uniq := make([]int, 0, len(points))
	for i := range points {
		duplicate := false
		for _, j := range uniq {
			if SquareDistance(&points[i], &points[j]) <= epsSqr {
				duplicate = true
				break
			}
		}
		if !duplicate {
			uniq = append(uniq, i)
		}
	}
	if len(uniq) < 4 {
		return nil, ErrHullTooFewPoints
	}

	// Find a non-degenerate initial tetrahedron.

	// 1. The two points with the greatest distance.
	i0 := 0
	i1 := 1
	var bestSqr float32
	for a := 0; a < len(uniq); a++ {
		for b := a + 1; b < len(uniq); b++ {
			if d := SquareDistance(&points[uniq[a]], &points[uniq[b]]); d > bestSqr {
				bestSqr = d
				i0, i1 = a, b
			}
		}
	}
	p0 := &points[uniq[i0]]
	p1 := &points[uniq[i1]]
	p01 := Sub(p1, p0)

	// 2. The point farthest from the line p0-p1.
	i2 := -1
	var bestArea float32
	for a := 0; a < len(uniq); a++ {
		if a == i0 || a == i1 {
			continue
		}
		pa := &points[uniq[a]]
		pa0 := Sub(pa, p0)
		cross := Cross(&p01, &pa0)
		// |cross| equals |p01| times the perpendicular point-to-line distance,
		// compare it against epsilon * |p01| without taking a square root.
		if area := cross.LengthSqr(); area > bestArea {
			bestArea = area
			i2 = a
		}
	}
	if i2 < 0 || bestArea <= epsSqr*p01.LengthSqr() {
		return nil, ErrHullCollinear
	}
	p2 := &points[uniq[i2]]
	p02 := Sub(p2, p0)
	planeNormal := Cross(&p01, &p02)

	// 3. The point farthest from the plane through p0, p1 and p2.
	i3 := -1
	var bestDist float32
	for a := 0; a < len(uniq); a++ {
		if a == i0 || a == i1 || a == i2 {
			continue
		}
		pa := &points[uniq[a]]
		pa0 := Sub(pa, p0)
		// |dot| equals |normal| times the point-to-plane distance.
		d := Dot(&planeNormal, &pa0)
		if d < 0 {
			d = -d
		}
		if d > bestDist {
			bestDist = d
			i3 = a
		}
	}
	if i3 < 0 || bestDist <= epsilon*planeNormal.Length() {
		return nil, ErrHullCoplanar
	}

	corners := [4]int{i0, i1, i2, i3}

	// The centroid of the four corners is strictly inside the
	// tetrahedron and therefore has a negative signed distance to every
	// outward oriented face, which makes it a reliable orientation
	// reference. A hull vertex cannot be used here: it lies on some
	// faces and is on the wrong side of the faces it does not touch.
	var centroid T
	for _, c := range corners {
		p := points[uniq[c]]
		centroid[0] += p[0]
		centroid[1] += p[1]
		centroid[2] += p[2]
	}
	centroid.Scale(0.25)

	// Build the four faces of the initial tetrahedron, each oriented so
	// that the centroid is on the negative (inside) side of the face.
	faces := make([]Face, 0, len(uniq)*2)
	for omit := 0; omit < 4; omit++ {
		face := Face{}
		k := 0
		for c := 0; c < 4; c++ {
			if c != omit {
				face[k] = uniq[corners[c]]
				k++
			}
		}
		orientFace(&face, &centroid, points, epsilon)
		faces = append(faces, face)
	}

	// Insert every remaining point incrementally. The four corner
	// positions in the de-duplicated slice are skipped explicitly; using a
	// fixed-size index array here would wrongly skip non-corner points
	// whose de-duplicated position happens to be below 4.
	used := map[int]bool{i0: true, i1: true, i2: true, i3: true}
	for a := 0; a < len(uniq); a++ {
		if used[a] {
			continue
		}
		idx := uniq[a]
		p := &points[idx]

		visible := make([]bool, len(faces))
		visibleCount := 0
		for f := range faces {
			// A point within +/-epsilon of a face plane is treated as
			// lying on that plane and does not see the face. Inserting a
			// coplanar point would split the face along an interior
			// diagonal and create redundant inner faces. A point that
			// genuinely expands the hull is strictly beyond at least one
			// adjacent face and is still inserted through that one.
			if faceDistance(&faces[f], p, points) > epsilon {
				visible[f] = true
				visibleCount++
			}
		}
		if visibleCount == 0 {
			// Point is inside the current hull or on its boundary.
			continue
		}

		// Count how often each (undirected) edge occurs among the visible
		// faces. An edge of exactly one visible face is a horizon edge;
		// edges shared by two visible faces are interior to the removed
		// region. The edge key is undirected because adjacent outward
		// oriented faces traverse their shared edge in opposite directions.
		type edge struct{ from, to int }
		edgeCount := make(map[edge]int, visibleCount*3)
		for f := range faces {
			if !visible[f] {
				continue
			}
			face := &faces[f]
			directed := [3]edge{
				{face[0], face[1]},
				{face[1], face[2]},
				{face[2], face[0]},
			}
			for _, e := range directed {
				key := e
				if key.to < key.from {
					key.from, key.to = key.to, key.from
				}
				edgeCount[key]++
			}
		}

		next := make([]Face, 0, len(faces)-visibleCount+len(edgeCount))
		for f := range faces {
			if !visible[f] {
				next = append(next, faces[f])
			}
		}
		// Emit one replacement face per horizon edge. Iterating the faces
		// in order instead of the map keeps the output deterministic. The
		// directed orientation of the edge in its visible face makes the
		// new face (from, to, p) point outward.
		for f := range faces {
			if !visible[f] {
				continue
			}
			face := &faces[f]
			directed := [3]edge{
				{face[0], face[1]},
				{face[1], face[2]},
				{face[2], face[0]},
			}
			for _, e := range directed {
				key := e
				if key.to < key.from {
					key.from, key.to = key.to, key.from
				}
				if edgeCount[key] == 1 {
					next = append(next, Face{e.from, e.to, idx})
				}
			}
		}
		faces = next
	}

	return &Hull{faces: faces, epsilon: epsilon}, nil
}

// faceDistance returns the normalized signed distance of p from the
// plane of face. Positive values mean p is on the outward side of the
// outward oriented face.
func faceDistance(face *Face, p *T, points []T) float32 {
	a := &points[face[0]]
	b := &points[face[1]]
	c := &points[face[2]]
	ab := Sub(b, a)
	ac := Sub(c, a)
	normal := Cross(&ab, &ac)
	length := normal.Length()
	if length == 0 {
		return 0
	}
	ap := Sub(p, a)
	return Dot(&normal, &ap) / length
}

// outsideFace reports whether p is on the outward side of face by more
// than the given point-to-plane distance tolerance.
func outsideFace(face *Face, p *T, points []T, epsilon float32) bool {
	return faceDistance(face, p, points) > epsilon
}

// orientFace swaps the first two vertices of face until inside is on the
// negative (interior) side of its plane, which gives the face an outward
// normal. A point strictly inside the hull has a negative signed distance
// to every outward oriented face.
func orientFace(face *Face, inside *T, points []T, epsilon float32) {
	if outsideFace(face, inside, points, epsilon) {
		face[0], face[1] = face[1], face[0]
	}
}
