package vec3

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

const hullTestEps = 1e-9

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
	center.Scale(1 / float64(len(referenced)))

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
	// vectors, enclosing a volume of exactly 1/6.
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

	counts := make([]int, 4)
	for i, face := range faces {
		if face[0] == face[1] || face[0] == face[2] || face[1] == face[2] {
			t.Fatalf("face %d references repeated vertices: %v", i, face)
		}
		for _, idx := range face {
			counts[idx]++
		}
	}
	for i, c := range counts {
		if c != 3 {
			t.Fatalf("vertex %d is referenced by %d faces, expected 3", i, c)
		}
	}

	assertOutward(t, hull, points)

	volume := hull.Volume(&points)
	if math.Abs(volume-1.0/6.0) > hullTestEps {
		t.Fatalf("expected volume 1/6, got %v", volume)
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

func TestConvexHullDuplicatesAndInterior(t *testing.T) {
	points := []T{
		{0, 0, 0},
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
		{0, 0, 0},
		{1, 0, 0},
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
	for _, idx := range []int{4, 5, 6, 7} {
		if !hull.ContainsPoint(&points[idx], &points) {
			t.Fatalf("hull does not contain duplicate/interior point %d", idx)
		}
	}
	assertOutward(t, hull, points)
}

func TestConvexHullCube(t *testing.T) {
	points := make([]T, 0, 9)
	for x := 0; x <= 1; x++ {
		for y := 0; y <= 1; y++ {
			for z := 0; z <= 1; z++ {
				points = append(points, T{float64(x), float64(y), float64(z)})
			}
		}
	}
	points = append(points, T{0.5, 0.5, 0.5})

	hull, err := ConvexHull(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(hull.Faces()) != 12 {
		t.Fatalf("expected 12 cube faces, got %d", len(hull.Faces()))
	}
	if volume := hull.Volume(&points); math.Abs(volume-1) > hullTestEps {
		t.Fatalf("expected cube volume 1, got %v", volume)
	}
	assertOutward(t, hull, points)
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
	center := points[8]
	if !hull.ContainsPoint(&center, &points) {
		t.Fatal("cube hull does not contain its interior center point")
	}
}

// TestConvexHullRandomized builds hulls of random point sets and checks
// that every input point is inside or on the boundary of the result.
func TestConvexHullRandomized(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for trial := 0; trial < 50; trial++ {
		n := 4 + r.Intn(40)
		points := make([]T, n)
		for i := range points {
			points[i] = T{r.Float64()*10 - 5, r.Float64()*10 - 5, r.Float64()*10 - 5}
		}
		hull, err := ConvexHull(points)
		if err != nil {
			t.Fatalf("trial %d: unexpected error: %v", trial, err)
		}
		if len(hull.Faces()) < 4 {
			t.Fatalf("trial %d: expected at least 4 faces, got %d", trial, len(hull.Faces()))
		}
		for i := range points {
			// Boundary points can exceed a face plane by floating point
			// noise only, so allow a small multiple of the build tolerance.
			eps := hull.Epsilon() * 8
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
		{"near coplanar", []T{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 1e-13}}, ErrHullCoplanar},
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
