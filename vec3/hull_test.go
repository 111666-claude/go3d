package vec3

import (
	"errors"
	"math/rand"
	"testing"

	f64vec3 "github.com/ungerik/go3d/float64/vec3"
)

const hullTestEps = 1e-5

// assertOutward checks that every face normal points away from the hull
// interior, approximated by the centroid of the hull vertices.
func assertOutward(t *testing.T, hull *Hull, points []T) {
	t.Helper()
	var center T
	referenced := map[int]bool{}
	for _, face := range hull.Faces() {
		for _, idx := range face {
			referenced[idx] = true
		}
	}
	for idx := range referenced {
		center.Add(&points[idx])
	}
	center.Scale(1 / float32(len(referenced)))

	for i, face := range hull.Faces() {
		a := &points[face[0]]
		b := &points[face[1]]
		c := &points[face[2]]
		ab := Sub(b, a)
		ac := Sub(c, a)
		normal := Cross(&ab, &ac)
		if normal.IsZero() {
			t.Fatalf("face %d has a zero (degenerate) normal", i)
		}
		centroid := T{
			(a[0] + b[0] + c[0]) / 3,
			(a[1] + b[1] + c[1]) / 3,
			(a[2] + b[2] + c[2]) / 3,
		}
		outward := Sub(&centroid, &center)
		if Dot(&normal, &outward) <= 0 {
			t.Fatalf("face %d does not point outward: normal=%v", i, normal)
		}
	}
}

func TestConvexHullTetrahedron(t *testing.T) {
	// Unit tetrahedron spanning the origin and the three unit axis
	// vectors. Every edge from the origin has length 1 and the enclosed
	// volume is exactly 1/6.
	points := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
	}
	hull, err := ConvexHull(points)
	if err != nil {
		t.Fatal(err)
	}

	faces := hull.Faces()
	if len(faces) != 4 {
		t.Fatalf("expected 4 outer faces, got %d", len(faces))
	}

	// Every face has to use three distinct vertices and every vertex
	// has to be referenced by exactly three faces.
	counts := make([]int, 4)
	for i, face := range faces {
		if face[0] == face[1] || face[0] == face[2] || face[1] == face[2] {
			t.Fatalf("face %d references repeated vertices: %v", i, face)
		}
		for _, idx := range face {
			if idx < 0 || idx > 3 {
				t.Fatalf("face %d references out of range index %d", i, idx)
			}
			counts[idx]++
		}
	}
	for i, c := range counts {
		if c != 3 {
			t.Fatalf("vertex %d is referenced by %d faces, expected 3", i, c)
		}
	}

	assertOutward(t, hull, points)

	// A unit tetrahedron encloses a volume of 1/6.
	volume := hull.Volume(&points)
	if d := volume - 1.0/6.0; d > hullTestEps || d < -hullTestEps {
		t.Fatalf("expected volume 1/6, got %v", volume)
	}

	// Every input vertex lies on the hull boundary and therefore has to
	// be referenced by at least one face; interior points are contained.
	referenced := map[int]bool{}
	for _, face := range hull.Faces() {
		for _, idx := range face {
			referenced[idx] = true
		}
	}
	for i := range points {
		if !referenced[i] {
			t.Fatalf("hull vertex %d is not part of any face", i)
		}
	}
	inner := T{0.1, 0.1, 0.1}
	if !hull.ContainsPoint(&inner, &points) {
		t.Fatal("hull does not contain an interior point")
	}
	outside := T{0, 0, 5}
	if hull.ContainsPoint(&outside, &points) {
		t.Fatal("hull contains a clearly outside point")
	}
}

func TestConvexHullRegularTetrahedron(t *testing.T) {
	// Regular tetrahedron with all edges of length 1. Its volume is
	// sqrt(2)/12, this also exercises non-axis-aligned faces.
	points := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0.5, sqrt3Half, 0},
		{0.5, sqrt3Half / 3, sqrt6Third},
	}
	hull, err := ConvexHull(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(hull.Faces()) != 4 {
		t.Fatalf("expected 4 outer faces, got %d", len(hull.Faces()))
	}
	want := sqrt2 / 12
	volume := hull.Volume(&points)
	if d := volume - want; d > hullTestEps || d < -hullTestEps {
		t.Fatalf("expected regular tetrahedron volume %v, got %v", want, volume)
	}
	assertOutward(t, hull, points)
	centroid := T{0.5, sqrt3Half / 3, sqrt6Third / 4}
	if !hull.ContainsPoint(&centroid, &points) {
		t.Fatal("hull does not contain its centroid")
	}
}

func TestConvexHullDuplicatesAndInterior(t *testing.T) {
	points := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		// Duplicates of existing vertices.
		{0, 0, 0},
		{1, 0, 0},
		// Interior points must not create extra faces.
		{0.1, 0.1, 0.1},
		{0.25, 0.2, 0.1},
	}
	hull, err := ConvexHull(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(hull.Faces()) != 4 {
		t.Fatalf("expected 4 faces, got %d", len(hull.Faces()))
	}
	for i, face := range hull.Faces() {
		for _, idx := range face {
			if idx > 3 {
				t.Fatalf("face %d references duplicate or interior point %d", i, idx)
			}
		}
	}
	// Interior points are contained by the hull; duplicates share the
	// coordinates of their referenced vertex.
	for _, idx := range []int{4, 5, 6, 7} {
		if !hull.ContainsPoint(&points[idx], &points) {
			t.Fatalf("hull does not contain duplicate/interior point %d", idx)
		}
	}
	assertOutward(t, hull, points)
}

// faceKey identifies a face by its unordered set of vertex indices.
func faceKey(face Face) [3]int {
	sorted := face
	for i := 1; i < 3; i++ {
		for j := i; j > 0 && sorted[j] < sorted[j-1]; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	return [3]int(sorted)
}

func TestConvexHullPermutation(t *testing.T) {
	points := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{0.5, 0.2, 0.1},
		{0.1, 0.1, 0.1},
	}
	hull, err := ConvexHull(points)
	if err != nil {
		t.Fatal(err)
	}

	shuffled := make([]T, len(points))
	copy(shuffled, points)
	r := rand.New(rand.NewSource(42))
	r.Shuffle(len(shuffled), func(i, j int) {
		shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
	})
	shuffledHull, err := ConvexHull(shuffled)
	if err != nil {
		t.Fatal(err)
	}

	if len(hull.Faces()) != len(shuffledHull.Faces()) {
		t.Fatalf("face count changed under permutation: %d vs %d",
			len(hull.Faces()), len(shuffledHull.Faces()))
	}
	// Re-key shuffled faces by the positions they reference so that the
	// two index spaces become comparable.
	expected := map[[3]int]bool{}
	for _, face := range hull.Faces() {
		expected[faceKey(face)] = true
	}
	got := map[[3]int]bool{}
	for _, face := range shuffledHull.Faces() {
		// Map every shuffled index back to the index of the same point
		// in the original ordering.
		original := Face{}
		for k, idx := range face {
			p := shuffled[idx]
			mapped := -1
			for j := range points {
				if points[j] == p {
					mapped = j
					break
				}
			}
			if mapped < 0 {
				t.Fatal("shuffled hull vertex not found in original input")
			}
			original[k] = mapped
		}
		got[faceKey(original)] = true
	}
	for key := range expected {
		if !got[key] {
			t.Fatalf("permutation lost equivalent face %v", key)
		}
	}
	if len(got) != len(expected) {
		t.Fatalf("permutation produced extra faces: %v", got)
	}

	if v1, v2 := hull.Volume(&points), shuffledHull.Volume(&shuffled); v1 != v2 {
		t.Fatalf("volume changed under permutation: %v vs %v", v1, v2)
	}
	assertOutward(t, shuffledHull, shuffled)
}

func TestConvexHullCube(t *testing.T) {
	points := make([]T, 0, 9)
	for x := 0; x <= 1; x++ {
		for y := 0; y <= 1; y++ {
			for z := 0; z <= 1; z++ {
				points = append(points, T{float32(x), float32(y), float32(z)})
			}
		}
	}
	points = append(points, T{0.5, 0.5, 0.5}) // interior point

	hull, err := ConvexHull(points)
	if err != nil {
		t.Fatal(err)
	}
	// A triangulated cube surface has 12 triangles.
	if len(hull.Faces()) != 12 {
		t.Fatalf("expected 12 cube faces, got %d", len(hull.Faces()))
	}
	if volume := hull.Volume(&points); volume < 1-hullTestEps || volume > 1+hullTestEps {
		t.Fatalf("expected cube volume 1, got %v", volume)
	}
	assertOutward(t, hull, points)
	// All eight cube corners must appear on the surface.
	cornerUsed := make([]bool, 8)
	for _, face := range hull.Faces() {
		for _, idx := range face {
			if idx < 8 {
				cornerUsed[idx] = true
			} else if idx != 8 {
				t.Fatalf("unexpected hull point index %d", idx)
			}
		}
	}
	for i, used := range cornerUsed {
		if !used {
			t.Fatalf("cube corner %d does not appear on the hull", i)
		}
	}
	// The center point is interior and must be contained.
	center := points[8]
	if !hull.ContainsPoint(&center, &points) {
		t.Fatal("cube hull does not contain its interior center point")
	}
	outside := T{-0.5, 0.5, 0.5}
	if hull.ContainsPoint(&outside, &points) {
		t.Fatal("cube hull contains an outside point")
	}
}

// TestConvexHullRandomized builds hulls of random point sets and checks
// that every input point is inside or on the boundary of the result and
// that all faces point outward.
func TestConvexHullRandomized(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for trial := 0; trial < 50; trial++ {
		n := 4 + r.Intn(40)
		points := make([]T, n)
		for i := range points {
			points[i] = T{
				r.Float32()*10 - 5,
				r.Float32()*10 - 5,
				r.Float32()*10 - 5,
			}
		}
		hull, err := ConvexHull(points)
		if err != nil {
			t.Fatalf("trial %d: unexpected error: %v", trial, err)
		}
		if len(hull.Faces()) < 4 {
			t.Fatalf("trial %d: expected at least 4 faces, got %d", trial, len(hull.Faces()))
		}
		// Boundary points can exceed a face plane by floating point
		// noise only, so allow a small multiple of the build tolerance.
		eps := hull.Epsilon() * 8
		for i := range points {
			for f := range hull.Faces() {
				if faceDistance(&hull.Faces()[f], &points[i], points) > eps {
					t.Fatalf("trial %d: input point %d %v outside face %d",
						trial, i, points[i], f)
				}
			}
		}
		assertOutward(t, hull, points)
		if volume := hull.Volume(&points); volume <= 0 {
			t.Fatalf("trial %d: non-positive volume %v", trial, volume)
		}
	}
}

func TestConvexHullDegenerate(t *testing.T) {
	cases := []struct {
		name   string
		points []T
		want   error
	}{
		{"empty", nil, ErrHullTooFewPoints},
		{"one point", []T{{1, 2, 3}}, ErrHullTooFewPoints},
		{"three points", []T{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, ErrHullTooFewPoints},
		{"duplicates only", []T{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}}, ErrHullTooFewPoints},
		{"collinear", []T{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}}, ErrHullCollinear},
		{"coplanar", []T{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}, ErrHullCoplanar},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ConvexHull(tc.points)
			if !errors.Is(err, tc.want) {
				t.Fatalf("expected %v, got %v", tc.want, err)
			}
		})
	}
}

func TestConvexHullNearDegenerate(t *testing.T) {
	// Points that are almost coplanar: the deviation is well inside the
	// default relative tolerance, so this must be reported as coplanar
	// instead of producing an unreliable sliver hull.
	flat := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{1, 1, 1e-9},
	}
	if _, err := ConvexHull(flat); !errors.Is(err, ErrHullCoplanar) {
		t.Fatalf("expected ErrHullCoplanar for near-coplanar input, got %v", err)
	}

	// A slightly larger but still small deviation is a valid (thin) hull.
	thin := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{1, 1, 1e-3},
	}
	hull, err := ConvexHull(thin)
	if err != nil {
		t.Fatal(err)
	}
	if len(hull.Faces()) != 4 {
		t.Fatalf("expected 4 faces of thin tetrahedron, got %d", len(hull.Faces()))
	}
	if volume := hull.Volume(&thin); volume <= 0 {
		t.Fatalf("expected positive volume, got %v", volume)
	}
	assertOutward(t, hull, thin)

	// Explicit tolerance makes the first input buildable too.
	hull, err = ConvexHullEpsilon(flat, 1e-12)
	if err != nil {
		t.Fatal(err)
	}
	if len(hull.Faces()) != 4 {
		t.Fatalf("expected 4 faces with explicit epsilon, got %d", len(hull.Faces()))
	}
}

func TestConvexHullFloat32Float64(t *testing.T) {
	f32Points := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{0.2, 0.2, 0.1},
	}
	f64Points := make([]f64vec3.T, len(f32Points))
	for i, p := range f32Points {
		f64Points[i] = f64vec3.T{float64(p[0]), float64(p[1]), float64(p[2])}
	}

	hull32, err := ConvexHull(f32Points)
	if err != nil {
		t.Fatal(err)
	}
	hull64, err := f64vec3.ConvexHull(f64Points)
	if err != nil {
		t.Fatal(err)
	}

	if len(hull32.Faces()) != len(hull64.Faces()) {
		t.Fatalf("face count mismatch: float32=%d float64=%d",
			len(hull32.Faces()), len(hull64.Faces()))
	}

	v32 := hull32.Volume(&f32Points)
	v64 := hull64.Volume(&f64Points)
	if d := float64(v32) - v64; d > hullTestEps || d < -hullTestEps {
		t.Fatalf("volume mismatch: float32=%v float64=%v", v32, v64)
	}

	// Face normals must agree in direction within the float32 precision.
	for i, face32 := range hull32.Faces() {
		face64 := hull64.Faces()[i]
		if face32 != Face(face64) {
			t.Fatalf("face %d index mismatch: %v vs %v", i, face32, face64)
		}
		n32v := hull32.FaceNormal(i, &f32Points)
		n32 := n32v.Normalized()
		n64v := hull64.FaceNormal(i, &f64Points)
		n64 := n64v.Normalized()
		for axis := 0; axis < 3; axis++ {
			if d := float64(n32[axis]) - n64[axis]; d > hullTestEps || d < -hullTestEps {
				t.Fatalf("normal axis %d mismatch on face %d: %v vs %v", axis, i, n32, n64)
			}
		}
	}
}

const (
	sqrt3Half  = float32(0.8660254037844386)
	sqrt6Third = float32(0.8164965809277260)
	sqrt2      = float32(1.4142135623730951)
)
