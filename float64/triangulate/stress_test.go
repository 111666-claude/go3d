package triangulate

import (
	"math"
	"math/rand"
	"testing"

	"github.com/ungerik/go3d/float64/vec3"
)

// polygonArea3D computes the area of a planar polygon via the cross products
// of consecutive edges relative to the first vertex.
func polygonArea3D(verts []vec3.T, normal *vec3.T) float64 {
	var sum float64
	for i := 1; i+1 < len(verts); i++ {
		a := vec3.Sub(&verts[i], &verts[0])
		b := vec3.Sub(&verts[i+1], &verts[0])
		cross := vec3.Cross(&a, &b)
		sum += vec3.Dot(&cross, normal)
	}
	return 0.5 * sum
}

// randomSimplePolygon builds a guaranteed-simple concave polygon.
// It starts from a convex regular polygon and pushes the midpoint of each
// edge inward toward the center by a small random fraction of its distance.
// Because every pushed point stays well inside the convex hull and edges
// only connect neighboring vertices around the boundary, the result cannot
// self-intersect, while the pushed points create concave corners.
func randomSimplePolygon(rng *rand.Rand, n int) []vec3.T {
	center := vec3.T{5, 5, 0}
	const radius = 5.0
	verts := make([]vec3.T, 0, 2*n)
	for i := 0; i < n; i++ {
		a0 := 2 * math.Pi * float64(i) / float64(n)
		a1 := 2 * math.Pi * float64(i+1) / float64(n)
		corner := vec3.T{
			center[0] + radius*float64(math.Cos(a0)),
			center[1] + radius*float64(math.Sin(a0)),
			0,
		}
		mid := vec3.T{
			center[0] + radius*float64(math.Cos((a0+a1)/2)),
			center[1] + radius*float64(math.Sin((a0+a1)/2)),
			0,
		}
		// Move the edge midpoint toward the center by at most 30% of its
		// distance. This keeps every notch strictly inside the hull.
		push := 0.05 + 0.25*rng.Float64()
		notch := vec3.T{
			mid[0] + (center[0]-mid[0])*push,
			mid[1] + (center[1]-mid[1])*push,
			0,
		}
		verts = append(verts, corner, notch)
	}
	return verts
}

// rotateZ rotates XY-plane vertices around the Z axis, then tilts them onto
// an arbitrary plane. Area and winding are preserved.
func rotateZ(verts []vec3.T, angle, tilt float64) ([]vec3.T, vec3.T) {
	cosA, sinA := float64(math.Cos(float64(angle))), float64(math.Sin(float64(angle)))
	cosT, sinT := float64(math.Cos(float64(tilt))), float64(math.Sin(float64(tilt)))
	out := make([]vec3.T, len(verts))
	for i, p := range verts {
		x := p[0]*cosA - p[1]*sinA
		y := p[0]*sinA + p[1]*cosA
		out[i] = vec3.T{x, y * cosT, y * sinT}
	}
	// Normal of the tilted plane: rotate (0,0,1) the same way.
	normal := vec3.T{0, -sinT, cosT}
	return out, normal
}

func TestRandomPolygons(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for trial := 0; trial < 200; trial++ {
		sides := 3 + rng.Intn(12)
		verts := randomSimplePolygon(rng, sides)
		n := len(verts)
		angle := rng.Float64() * 2 * math.Pi
		tilt := rng.Float64() * math.Pi
		moved, normal := rotateZ(verts, angle, tilt)

		tris, err := Polygon(moved)
		if err != nil {
			t.Fatalf("trial %d (n=%d): unexpected error: %v", trial, n, err)
		}
		if len(tris) != n-2 {
			t.Fatalf("trial %d: expected %d triangles, got %d", trial, n-2, len(tris))
		}

		wantArea := polygonArea3D(moved, &normal)
		var gotArea float64
		for _, tri := range tris {
			signed := triangleArea3DSigned(moved, tri, &normal)
			if signed <= 0 {
				t.Fatalf("trial %d: triangle %v has wrong winding", trial, tri)
			}
			gotArea += signed
		}
		if math.Abs(float64(gotArea-wantArea)) > 1e-9*float64(n) {
			t.Fatalf("trial %d: area mismatch: got %f want %f", trial, gotArea, wantArea)
		}
	}
}

// TestLargeCoordinates checks large-coordinate inputs where relative
// tolerances matter. The shape is the area-3 L-shape translated far from
// the origin.
func TestLargeCoordinates(t *testing.T) {
	const off float64 = 1e8
	base := lShape()
	verts := make([]vec3.T, len(base))
	for i := range base {
		verts[i] = vec3.T{base[i][0] + off, base[i][1] + off, base[i][2]}
	}
	tris, err := Polygon(verts)
	if err != nil {
		t.Fatal(err)
	}
	if len(tris) != 4 {
		t.Fatalf("expected 4 triangles, got %d", len(tris))
	}
	var total float64
	for _, tri := range tris {
		total += triangleArea3D(verts, tri)
	}
	// float64 loses precision for coordinates around 1e5, so allow a
	// looser absolute tolerance scaled with the coordinate magnitude.
	if math.Abs(float64(total-3)) > 1e-8 {
		t.Fatalf("expected area 3, got %f", total)
	}
}
