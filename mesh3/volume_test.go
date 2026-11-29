package mesh3

import (
	"errors"
	"math"
	"testing"

	mesh3f64 "github.com/ungerik/go3d/float64/mesh3"
	vec3f64 "github.com/ungerik/go3d/float64/vec3"
	"github.com/ungerik/go3d/vec3"
)

// Unit tetrahedron with outward (counter-clockwise seen from outside) winding.
// Volume 1/6, centroid (1/4, 1/4, 1/4).
var tetraVertices = []vec3.T{
	{0, 0, 0},
	{1, 0, 0},
	{0, 1, 0},
	{0, 0, 1},
}

var tetraTriangles = [][3]int{
	{0, 2, 1}, // z = 0 plane, normal -z
	{0, 1, 3}, // y = 0 plane, normal -y
	{0, 3, 2}, // x = 0 plane, normal -x
	{1, 2, 3}, // slanted face, normal +x+y+z
}

// Box from (0,0,0) to (2,2,2). Volume 8, centroid (1,1,1).
var boxVertices = []vec3.T{
	{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0},
	{0, 0, 2}, {2, 0, 2}, {2, 2, 2}, {0, 2, 2},
}

var boxTriangles = [][3]int{
	{0, 2, 1}, {0, 3, 2}, // bottom
	{4, 5, 6}, {4, 6, 7}, // top
	{0, 1, 5}, {0, 5, 4}, // front
	{3, 7, 6}, {3, 6, 2}, // back
	{0, 4, 7}, {0, 7, 3}, // left
	{1, 2, 6}, {1, 6, 5}, // right
}

func reverseWinding(triangles [][3]int) [][3]int {
	reversed := make([][3]int, len(triangles))
	for i, tri := range triangles {
		reversed[i] = [3]int{tri[0], tri[2], tri[1]}
	}
	return reversed
}

func translatedVertices(vertices []vec3.T, offset vec3.T) []vec3.T {
	moved := make([]vec3.T, len(vertices))
	for i, v := range vertices {
		moved[i] = vec3.T{v[0] + offset[0], v[1] + offset[1], v[2] + offset[2]}
	}
	return moved
}

func assertVolumeResult(t *testing.T, got VolumeResult, err error, wantVolume float64, wantCentroid vec3.T, volumeTol, centroidTol float32) {
	t.Helper()
	if err != nil {
		t.Fatalf("Volume returned error: %v", err)
	}
	if math.Abs(got.Volume-wantVolume) > wantVolume*float64(volumeTol) {
		t.Errorf("Volume = %v, want %v (tolerance %v)", got.Volume, wantVolume, volumeTol)
	}
	if got.SignedVolume < 0 {
		t.Errorf("SignedVolume = %v, want positive for outward winding", got.SignedVolume)
	}
	if math.Abs(got.SignedVolume) != got.Volume {
		t.Errorf("Volume = %v, want abs(SignedVolume = %v)", got.Volume, got.SignedVolume)
	}
	for k := 0; k < 3; k++ {
		if diff := float32(math.Abs(float64(got.Centroid[k] - wantCentroid[k]))); diff > centroidTol {
			t.Errorf("Centroid[%d] = %v, want %v (difference %v, tolerance %v)",
				k, got.Centroid[k], wantCentroid[k], diff, centroidTol)
		}
	}
}

func TestVolume_UnitTetrahedron(t *testing.T) {
	got, err := Volume(tetraVertices, tetraTriangles)
	wantCentroid := vec3.T{0.25, 0.25, 0.25}
	assertVolumeResult(t, got, err, 1.0/6.0, wantCentroid, 1e-6, 1e-6)
	if math.Abs(got.SignedVolume-1.0/6.0) > 1e-9 {
		t.Errorf("SignedVolume = %v, want %v", got.SignedVolume, 1.0/6.0)
	}
}

func TestVolume_Box(t *testing.T) {
	got, err := Volume(boxVertices, boxTriangles)
	assertVolumeResult(t, got, err, 8, vec3.T{1, 1, 1}, 1e-6, 1e-6)
}

func TestVolume_ReversedWinding(t *testing.T) {
	reversed, err := Volume(tetraVertices, reverseWinding(tetraTriangles))
	if err != nil {
		t.Fatalf("Volume returned error for reversed winding: %v", err)
	}
	if math.Abs(reversed.SignedVolume+1.0/6.0) > 1e-9 {
		t.Errorf("SignedVolume = %v, want %v for reversed winding", reversed.SignedVolume, -1.0/6.0)
	}
	if math.Abs(reversed.Volume-1.0/6.0) > 1e-9 {
		t.Errorf("Volume = %v, want %v for reversed winding", reversed.Volume, 1.0/6.0)
	}
	want := vec3.T{0.25, 0.25, 0.25}
	for k := 0; k < 3; k++ {
		if math.Abs(float64(reversed.Centroid[k]-want[k])) > 1e-6 {
			t.Errorf("Centroid[%d] = %v, want %v for reversed winding", k, reversed.Centroid[k], want[k])
		}
	}
}

func TestVolume_TranslationInvariance(t *testing.T) {
	offset := vec3.T{10, -3, 7}
	got, err := Volume(translatedVertices(tetraVertices, offset), tetraTriangles)
	if err != nil {
		t.Fatalf("Volume returned error for translated mesh: %v", err)
	}
	if math.Abs(got.SignedVolume-1.0/6.0) > 1e-9 {
		t.Errorf("SignedVolume = %v, want %v for translated mesh", got.SignedVolume, 1.0/6.0)
	}
	want := vec3.T{0.25 + offset[0], 0.25 + offset[1], 0.25 + offset[2]}
	for k := 0; k < 3; k++ {
		if math.Abs(float64(got.Centroid[k]-want[k])) > 1e-5 {
			t.Errorf("Centroid[%d] = %v, want %v for translated mesh", k, got.Centroid[k], want[k])
		}
	}
}

// subdivideTriangle replaces tri by a fan of three triangles around its
// centroid and recurses depth times, appending the new vertices.
func subdivideTriangle(vertices *[]vec3.T, tri [3]int, depth int) [][3]int {
	if depth == 0 {
		return [][3]int{tri}
	}
	p, q, r := (*vertices)[tri[0]], (*vertices)[tri[1]], (*vertices)[tri[2]]
	*vertices = append(*vertices, vec3.T{
		(p[0] + q[0] + r[0]) / 3,
		(p[1] + q[1] + r[1]) / 3,
		(p[2] + q[2] + r[2]) / 3,
	})
	g := len(*vertices) - 1

	var out [][3]int
	for _, child := range [][3]int{
		{tri[0], tri[1], g},
		{tri[1], tri[2], g},
		{tri[2], tri[0], g},
	} {
		out = append(out, subdivideTriangle(vertices, child, depth-1)...)
	}
	return out
}

// TestVolume_SubdivisionDoesNotMoveCentroid checks that the centroid is
// volume-weighted. A naive average of the vertices would be pulled towards
// the densely subdivided top face, the volume centroid must not move.
func TestVolume_SubdivisionDoesNotMoveCentroid(t *testing.T) {
	vertices := append([]vec3.T(nil), boxVertices...)
	triangles := append([][3]int(nil), boxTriangles...)

	// The top face is made of triangles 2 and 3. Subdivide triangle 2
	// recursively; its boundary edges stay intact, so the mesh stays closed.
	subdivided := subdivideTriangle(&vertices, triangles[2], 4)
	triangles = append(triangles[:2], append(subdivided, triangles[3:]...)...)

	got, err := Volume(vertices, triangles)
	assertVolumeResult(t, got, err, 8, vec3.T{1, 1, 1}, 1e-6, 1e-6)

	// The naive vertex average is biased far above the true centroid.
	var average vec3.T
	for _, v := range vertices {
		average[0] += v[0]
		average[1] += v[1]
		average[2] += v[2]
	}
	average.Scale(1 / float32(len(vertices)))
	if math.Abs(float64(average[2]-got.Centroid[2])) < 0.1 {
		t.Errorf("naive vertex average %v is too close to the volume centroid %v, the test has no teeth",
			average, got.Centroid)
	}
}

func TestVolume_Errors(t *testing.T) {
	validVertices := tetraVertices
	validTriangles := tetraTriangles

	nonFinite := append([]vec3.T(nil), validVertices...)
	nonFinite[0][1] = float32(math.NaN())
	infinite := append([]vec3.T(nil), validVertices...)
	infinite[2][0] = float32(math.Inf(1))

	collinear := append([]vec3.T(nil), validVertices...)
	collinear = append(collinear, vec3.T{2, 0, 0})

	open := validTriangles[:len(validTriangles)-1]

	nonManifoldVertices := append([]vec3.T(nil), validVertices...)
	nonManifoldVertices = append(nonManifoldVertices, vec3.T{1, 1, 1})
	nonManifold := append([][3]int(nil), validTriangles...)
	// Edge 0-1 is already used twice; this triangle makes it non-manifold.
	nonManifold = append(nonManifold, [3]int{1, 0, 4})

	inconsistent := append([][3]int(nil), validTriangles...)
	inconsistent[3] = [3]int{1, 3, 2} // flip the slanted face

	// A closed, consistently wound mesh that lies in a plane.
	flatVertices := []vec3.T{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
	flatTriangles := [][3]int{{0, 1, 2}, {0, 2, 1}}

	tests := []struct {
		name      string
		vertices  []vec3.T
		triangles [][3]int
		want      error
	}{
		{"no vertices", nil, nil, ErrNoVertices},
		{"empty vertices", []vec3.T{}, validTriangles, ErrNoVertices},
		{"no triangles", validVertices, nil, ErrNoTriangles},
		{"empty triangles", validVertices, [][3]int{}, ErrNoTriangles},
		{"NaN vertex", nonFinite, validTriangles, ErrVertexNotFinite},
		{"infinite vertex", infinite, validTriangles, ErrVertexNotFinite},
		{"index too large", validVertices, [][3]int{{0, 1, 4}}, ErrVertexIndex},
		{"negative index", validVertices, [][3]int{{0, -1, 2}}, ErrVertexIndex},
		{"repeated index", validVertices, [][3]int{{0, 0, 1}}, ErrDegenerateTriangle},
		{"collinear face", collinear, [][3]int{{0, 1, 4}}, ErrDegenerateTriangle},
		{"open edge", validVertices, open, ErrOpenEdge},
		{"non-manifold edge", nonManifoldVertices, nonManifold, ErrNonManifoldEdge},
		{"inconsistent winding", validVertices, inconsistent, ErrInconsistentWinding},
		{"zero volume", flatVertices, flatTriangles, ErrZeroVolume},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := Volume(test.vertices, test.triangles)
			if !errors.Is(err, test.want) {
				t.Fatalf("Volume error = %v, want %v", err, test.want)
			}
			if got != (VolumeResult{}) {
				t.Errorf("Volume returned %+v together with an error, want the zero value", got)
			}
		})
	}
}

// TestVolume_ConsistentWithFloat64 checks that the float32 query agrees with
// the float64 query on the same geometry.
func TestVolume_ConsistentWithFloat64(t *testing.T) {
	subdividedVertices := append([]vec3.T(nil), boxVertices...)
	subdividedTriangles := append([][3]int(nil), boxTriangles...)
	subdivided := subdivideTriangle(&subdividedVertices, subdividedTriangles[2], 3)
	subdividedTriangles = append(subdividedTriangles[:2], append(subdivided, subdividedTriangles[3:]...)...)

	cases := []struct {
		name      string
		vertices  []vec3.T
		triangles [][3]int
	}{
		{"tetrahedron", tetraVertices, tetraTriangles},
		{"tetrahedron reversed", tetraVertices, reverseWinding(tetraTriangles)},
		{"tetrahedron translated", translatedVertices(tetraVertices, vec3.T{10, -3, 7}), tetraTriangles},
		{"box", boxVertices, boxTriangles},
		{"box subdivided", subdividedVertices, subdividedTriangles},
		{"fractional vertices", []vec3.T{
			{0.1, 0.2, 0.3}, {1.7, 0.2, 0.3}, {0.1, 1.9, 0.3}, {0.1, 0.2, 2.3},
		}, tetraTriangles},
	}

	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			vertices64 := make([]vec3f64.T, len(test.vertices))
			for i, v := range test.vertices {
				vertices64[i] = vec3f64.T{float64(v[0]), float64(v[1]), float64(v[2])}
			}
			want, err := mesh3f64.Volume(vertices64, test.triangles)
			if err != nil {
				t.Fatalf("float64 Volume returned error: %v", err)
			}
			got, err := Volume(test.vertices, test.triangles)
			if err != nil {
				t.Fatalf("float32 Volume returned error: %v", err)
			}
			if math.Abs(got.Volume-want.Volume) > want.Volume*1e-12 {
				t.Errorf("Volume = %v, float64 gives %v", got.Volume, want.Volume)
			}
			if math.Abs(got.SignedVolume-want.SignedVolume) > math.Abs(want.SignedVolume)*1e-12 {
				t.Errorf("SignedVolume = %v, float64 gives %v", got.SignedVolume, want.SignedVolume)
			}
			for k := 0; k < 3; k++ {
				if diff := math.Abs(float64(got.Centroid[k]) - want.Centroid[k]); diff > 1e-6 {
					t.Errorf("Centroid[%d] = %v, float64 gives %v", k, got.Centroid[k], want.Centroid[k])
				}
			}
		})
	}
}
