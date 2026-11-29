package meshsection

import (
	"testing"

	vec3 "github.com/ungerik/go3d/vec3"
)

// cubeVertices returns the 8 corners of the axis aligned cube [0,2]^3.
func cubeVertices() []vec3.T {
	return []vec3.T{
		{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0},
		{0, 0, 2}, {2, 0, 2}, {2, 2, 2}, {0, 2, 2},
	}
}

// cubeIndices returns 12 triangles (2 per face) for cubeVertices.
func cubeIndices() []int {
	return []int{
		0, 2, 1, 0, 3, 2, // bottom
		4, 5, 6, 4, 6, 7, // top
		0, 1, 5, 0, 5, 4, // front
		2, 3, 7, 2, 7, 6, // back
		1, 2, 6, 1, 6, 5, // right
		3, 0, 4, 3, 4, 7, // left
	}
}

func sectionEdgeLengths(s *Section) []float32 {
	n := len(s.Points)
	count := n - 1
	if s.Closed {
		count = n
	}
	lengths := make([]float32, 0, count)
	for i := 0; i < count; i++ {
		a := &s.Points[i]
		b := &s.Points[(i+1)%n]
		lengths = append(lengths, vec3.Distance(a, b))
	}
	return lengths
}

// TestCubeMidHeightSection cuts a triangulated cube at half height and
// expects a single closed square loop with four edges of length 2.
func TestCubeMidHeightSection(t *testing.T) {
	sections := Intersect(cubeVertices(), cubeIndices(), Plane{Normal: vec3.T{0, 0, 1}, D: 1})
	if len(sections) != 1 {
		t.Fatalf("expected 1 section, got %d", len(sections))
	}
	s := &sections[0]
	if !s.Closed {
		t.Fatal("expected a closed loop")
	}
	if len(s.Points) != 4 {
		t.Fatalf("expected 4 points, got %d", len(s.Points))
	}
	for _, p := range s.Points {
		if abs32(p[2]-1) > 1e-5 {
			t.Errorf("point %v not on the cutting plane", p)
		}
	}
	for _, l := range sectionEdgeLengths(s) {
		if abs32(l-2) > 1e-4 {
			t.Errorf("expected edge length 2, got %v", l)
		}
	}
}

// TestCubeTiltedPlane cuts the cube with a non axis aligned plane and
// checks that the loop closes and lies on the plane.
func TestCubeTiltedPlane(t *testing.T) {
	plane := Plane{Normal: vec3.T{1, 2, 3}, D: 5}
	sections := Intersect(cubeVertices(), cubeIndices(), plane)
	if len(sections) != 1 {
		t.Fatalf("expected 1 section, got %d", len(sections))
	}
	s := &sections[0]
	if !s.Closed {
		t.Fatal("expected a closed loop")
	}
	n := plane.Normal.Normalized()
	for _, p := range s.Points {
		if d := vec3.Dot(&n, &p) - plane.D/plane.Normal.Length(); abs32(d) > 1e-4 {
			t.Errorf("point %v not on the cutting plane (distance %v)", p, d)
		}
	}
}

// TestPlaneThroughVertex cuts a single triangle with a plane passing
// exactly through one vertex and crossing the opposite edge.
func TestPlaneThroughVertex(t *testing.T) {
	vertices := []vec3.T{{0, 0, 0}, {2, 0, 0}, {0, 2, 2}}
	indices := []int{0, 1, 2}
	// Plane x - z = 0 passes exactly through v0 and crosses edge v1-v2:
	// v0: 0 (on), v1: 2 (positive), v2: -2 (negative).
	sections := Intersect(vertices, indices, Plane{Normal: vec3.T{1, 0, -1}, D: 0})
	if len(sections) != 1 {
		t.Fatalf("expected 1 section, got %d", len(sections))
	}
	s := &sections[0]
	if s.Closed {
		t.Fatal("expected an open polyline")
	}
	if len(s.Points) != 2 {
		t.Fatalf("expected 2 points, got %d", len(s.Points))
	}
	// One endpoint must be the vertex (0,0,0), the other the midpoint of
	// edge v1-v2: (1,1,1).
	want := [2]vec3.T{{0, 0, 0}, {1, 1, 1}}
	for _, w := range want {
		found := false
		for _, p := range s.Points {
			if vec3.Distance(&p, &w) < 1e-4 {
				found = true
			}
		}
		if !found {
			t.Errorf("expected point %v in section %v", w, s.Points)
		}
	}
}

// TestPlaneAlongEdge cuts a single triangle with a plane containing one of
// its edges. The edge itself is the section.
func TestPlaneAlongEdge(t *testing.T) {
	vertices := []vec3.T{{0, 0, 0}, {2, 0, 0}, {1, 2, 1}}
	indices := []int{0, 1, 2}
	sections := Intersect(vertices, indices, Plane{Normal: vec3.T{0, 0, 1}, D: 0})
	if len(sections) != 1 {
		t.Fatalf("expected 1 section, got %d", len(sections))
	}
	s := &sections[0]
	if s.Closed {
		t.Fatal("expected an open polyline")
	}
	if len(s.Points) != 2 {
		t.Fatalf("expected 2 points, got %d", len(s.Points))
	}
	if l := vec3.Distance(&s.Points[0], &s.Points[1]); abs32(l-2) > 1e-4 {
		t.Errorf("expected section length 2, got %v", l)
	}
}

// TestMultipleComponents cuts two separated cubes and expects two loops.
func TestMultipleComponents(t *testing.T) {
	vertices := cubeVertices()
	indices := cubeIndices()
	// Append a second cube shifted by (10, 0, 0).
	offset := len(vertices)
	shift := vec3.T{10, 0, 0}
	for _, v := range cubeVertices() {
		vertices = append(vertices, *v.Add(&shift))
	}
	for _, i := range cubeIndices() {
		indices = append(indices, i+offset)
	}
	sections := Intersect(vertices, indices, Plane{Normal: vec3.T{0, 0, 1}, D: 1})
	if len(sections) != 2 {
		t.Fatalf("expected 2 sections, got %d", len(sections))
	}
	for i := range sections {
		s := &sections[i]
		if !s.Closed || len(s.Points) != 4 {
			t.Errorf("section %d: expected closed 4-point loop, got closed=%v points=%d", i, s.Closed, len(s.Points))
		}
		for _, l := range sectionEdgeLengths(s) {
			if abs32(l-2) > 1e-4 {
				t.Errorf("section %d: expected edge length 2, got %v", i, l)
			}
		}
	}
}

// TestNonClosedMesh cuts a single quad (two triangles) and expects one
// open polyline without a duplicated point on the shared edge.
func TestNonClosedMesh(t *testing.T) {
	// Vertical quad in the y=0 plane, spanning x in [0,2], z in [0,2].
	vertices := []vec3.T{{0, 0, 0}, {2, 0, 0}, {2, 0, 2}, {0, 0, 2}}
	indices := []int{0, 1, 2, 0, 2, 3}
	sections := Intersect(vertices, indices, Plane{Normal: vec3.T{0, 0, 1}, D: 1})
	if len(sections) != 1 {
		t.Fatalf("expected 1 section, got %d", len(sections))
	}
	s := &sections[0]
	if s.Closed {
		t.Fatal("expected an open polyline")
	}
	if len(s.Points) != 2 {
		t.Fatalf("expected 2 points (shared edge merged), got %d: %v", len(s.Points), s.Points)
	}
	if l := vec3.Distance(&s.Points[0], &s.Points[1]); abs32(l-2) > 1e-4 {
		t.Errorf("expected section length 2, got %v", l)
	}
}

// TestDegenerateTriangles ensures degenerate triangles do not break the
// extraction and do not contribute to the result.
func TestDegenerateTriangles(t *testing.T) {
	vertices := append(cubeVertices(), vec3.T{5, 5, 5})
	indices := append(cubeIndices(),
		8, 8, 8, // repeated index
		8, 8, 0, // repeated index
	)
	sections := Intersect(vertices, indices, Plane{Normal: vec3.T{0, 0, 1}, D: 1})
	if len(sections) != 1 {
		t.Fatalf("expected 1 section, got %d", len(sections))
	}
	if !sections[0].Closed || len(sections[0].Points) != 4 {
		t.Fatalf("expected closed 4-point loop, got %+v", sections[0])
	}
}

// TestDeterministicOrder runs the extraction twice on shuffled-free input
// and requires identical output.
func TestDeterministicOrder(t *testing.T) {
	plane := Plane{Normal: vec3.T{1, 2, 3}, D: 5}
	a := Intersect(cubeVertices(), cubeIndices(), plane)
	b := Intersect(cubeVertices(), cubeIndices(), plane)
	if len(a) != len(b) {
		t.Fatalf("section count differs: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i].Closed != b[i].Closed || len(a[i].Points) != len(b[i].Points) {
			t.Fatalf("section %d differs", i)
		}
		for j := range a[i].Points {
			if a[i].Points[j] != b[i].Points[j] {
				t.Fatalf("section %d point %d differs: %v vs %v", i, j, a[i].Points[j], b[i].Points[j])
			}
		}
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}
