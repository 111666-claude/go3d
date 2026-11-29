package meshsection

import (
	"testing"

	meshsection32 "github.com/ungerik/go3d/meshsection"
	vec3 "github.com/ungerik/go3d/float64/vec3"
	vec3f32 "github.com/ungerik/go3d/vec3"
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
	n := len(s.Points)
	for i := 0; i < n; i++ {
		a := &s.Points[i]
		b := &s.Points[(i+1)%n]
		if l := vec3.Distance(a, b); abs64(l-2) > 1e-9 {
			t.Errorf("expected edge length 2, got %v", l)
		}
	}
}

// TestCorrespondsToFloat32 cuts the same cube with the float32 and the
// float64 implementation and requires the sections to correspond within
// tolerance.
func TestCorrespondsToFloat32(t *testing.T) {
	planes := []Plane{
		{Normal: vec3.T{0, 0, 1}, D: 1},
		{Normal: vec3.T{1, 2, 3}, D: 5},
		{Normal: vec3.T{1, 0, -1}, D: 0.5},
	}
	vertices := cubeVertices()
	indices := cubeIndices()

	vertices32 := make([]vec3f32.T, len(vertices))
	for i, v := range vertices {
		vertices32[i] = vec3f32.T{float32(v[0]), float32(v[1]), float32(v[2])}
	}

	for _, plane := range planes {
		sections64 := Intersect(vertices, indices, plane)
		plane32 := meshsection32.Plane{
			Normal: vec3f32.T{float32(plane.Normal[0]), float32(plane.Normal[1]), float32(plane.Normal[2])},
			D:      float32(plane.D),
		}
		sections32 := meshsection32.Intersect(vertices32, indices, plane32)

		if len(sections64) != len(sections32) {
			t.Fatalf("plane %v: section count differs: float64 %d, float32 %d", plane.Normal, len(sections64), len(sections32))
		}
		for i := range sections64 {
			s64, s32 := &sections64[i], &sections32[i]
			if s64.Closed != s32.Closed {
				t.Fatalf("plane %v section %d: closed differs", plane.Normal, i)
			}
			if len(s64.Points) != len(s32.Points) {
				t.Fatalf("plane %v section %d: point count differs: float64 %d, float32 %d",
					plane.Normal, i, len(s64.Points), len(s32.Points))
			}
			for j, p64 := range s64.Points {
				p32 := s32.Points[j]
				d := vec3.Distance(&p64, &vec3.T{float64(p32[0]), float64(p32[1]), float64(p32[2])})
				if d > 1e-4 {
					t.Errorf("plane %v section %d point %d: float64 %v vs float32 %v (distance %v)",
						plane.Normal, i, j, p64, p32, d)
				}
			}
		}
	}
}

func abs64(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
