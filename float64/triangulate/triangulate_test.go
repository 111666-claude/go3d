package triangulate

import (
	"math"
	"testing"

	"github.com/ungerik/go3d/float64/vec3"
)

// lShape returns an L-shaped hexagon in the z=0 plane.
// It is the union of a 2x1 bottom bar and a 1x1 upper-left bar,
// so its total area is 3.
func lShape() []vec3.T {
	return []vec3.T{
		{0, 0, 0},
		{2, 0, 0},
		{2, 1, 0},
		{1, 1, 0},
		{1, 2, 0},
		{0, 2, 0},
	}
}

func reverse(verts []vec3.T) []vec3.T {
	out := make([]vec3.T, len(verts))
	for i := range verts {
		out[i] = verts[len(verts)-1-i]
	}
	return out
}

// triangleArea3D returns the unsigned area of a triangle in 3D.
func triangleArea3D(verts []vec3.T, t Triangle) float64 {
	a := verts[t[0]]
	b := verts[t[1]]
	c := verts[t[2]]
	ab := vec3.Sub(&b, &a)
	ac := vec3.Sub(&c, &a)
	cross := vec3.Cross(&ab, &ac)
	return 0.5 * cross.Length()
}

// triangleArea3DSigned returns the signed area relative to unit normal n,
// i.e. it is positive when the triangle winds counter-clockwise around n.
func triangleArea3DSigned(verts []vec3.T, t Triangle, n *vec3.T) float64 {
	a := verts[t[0]]
	b := verts[t[1]]
	c := verts[t[2]]
	ab := vec3.Sub(&b, &a)
	ac := vec3.Sub(&c, &a)
	cross := vec3.Cross(&ab, &ac)
	return 0.5 * vec3.Dot(&cross, n)
}

// pointInTriangle2D is a strict (interior-only, edge-exclusive) containment
// test in the XY plane that handles both winding orders.
func pointInTriangle2D(px, py float64, verts []vec3.T, t Triangle) bool {
	// cross of edge (B-A) with (P-A)
	side := func(a, b *vec3.T) float64 {
		return (b[0]-a[0])*(py-a[1]) - (b[1]-a[1])*(px-a[0])
	}
	a, b, c := &verts[t[0]], &verts[t[1]], &verts[t[2]]
	d1 := side(a, b)
	d2 := side(b, c)
	d3 := side(c, a)
	if d1 == 0 || d2 == 0 || d3 == 0 {
		return false // on an edge
	}
	allPos := d1 > 0 && d2 > 0 && d3 > 0
	allNeg := d1 < 0 && d2 < 0 && d3 < 0
	return allPos || allNeg
}

// verifyTriangulation checks the common invariants: vertex count minus two
// triangles, valid indices, exact total area and full non-overlapping
// coverage on a dense sampling grid.
func verifyTriangulation(t *testing.T, verts []vec3.T, tris []Triangle, wantArea float64, tol float64) {
	t.Helper()

	if len(tris) != len(verts)-2 {
		t.Fatalf("expected %d triangles, got %d", len(verts)-2, len(tris))
	}

	total := float64(0)
	for _, tri := range tris {
		for _, idx := range tri {
			if idx < 0 || idx >= len(verts) {
				t.Fatalf("triangle references out-of-range index %d", idx)
			}
		}
		total += triangleArea3D(verts, tri)
	}
	if math.Abs(float64(total-wantArea)) > float64(tol) {
		t.Fatalf("expected total area %f, got %f", wantArea, total)
	}

	// Sample a fine grid inside the bounding box: every point inside the
	// polygon must be covered by exactly one triangle. Irrational multipliers
	// prevent sample points from lining up with polygon edges or with the
	// internal diagonals (e.g. y=x of the L-shape).
	const steps = 150
	insidePoly := 0
	covered := 0
	for i := 0; i < steps; i++ {
		for j := 0; j < steps; j++ {
			px := (float64(i) + 0.37) * 2 / float64(steps)
			py := (float64(j) + 0.71) * 2 / float64(steps)
			if !pointInPolygonXY(px, py, verts) {
				continue
			}
			insidePoly++
			hits := 0
			for _, tri := range tris {
				if pointInTriangle2D(px, py, verts, tri) {
					hits++
				}
			}
			if hits != 1 {
				t.Fatalf("point (%f,%f) covered by %d triangles, expected 1", px, py, hits)
			}
			covered++
		}
	}
	if covered != insidePoly || covered == 0 {
		t.Fatalf("coverage check failed: %d of %d interior points covered", covered, insidePoly)
	}
}

// pointInPolygonXY is a ray-casting test for XY-plane polygons.
func pointInPolygonXY(px, py float64, verts []vec3.T) bool {
	inside := false
	n := len(verts)
	j := n - 1
	for i := 0; i < n; i++ {
		xi, yi := verts[i][0], verts[i][1]
		xj, yj := verts[j][0], verts[j][1]
		if (yi > py) != (yj > py) &&
			px < (xj-xi)*(py-yi)/(yj-yi)+xi {
			inside = !inside
		}
		j = i
	}
	return inside
}

func TestLShape(t *testing.T) {
	verts := lShape()
	tris, err := Polygon(verts)
	if err != nil {
		t.Fatal(err)
	}
	if len(tris) != 4 {
		t.Fatalf("expected 4 triangles for the L-shaped hexagon, got %d", len(tris))
	}
	verifyTriangulation(t, verts, tris, 3, 1e-9)

	// All triangles must wind counter-clockwise around +Z.
	normal := vec3.UnitZ
	for _, tri := range tris {
		if triangleArea3DSigned(verts, tri, &normal) <= 0 {
			t.Fatalf("triangle %v has wrong winding", tri)
		}
	}
}

func TestLShapeClockwise(t *testing.T) {
	verts := reverse(lShape())
	tris, err := Polygon(verts)
	if err != nil {
		t.Fatal(err)
	}
	if len(tris) != 4 {
		t.Fatalf("expected 4 triangles, got %d", len(tris))
	}

	var total float64
	normal := vec3.UnitZ
	for _, tri := range tris {
		signed := triangleArea3DSigned(verts, tri, &normal)
		if signed >= 0 {
			t.Fatalf("triangle %v should keep the clockwise winding", tri)
		}
		total += -signed
	}
	if math.Abs(float64(total-3)) > 1e-9 {
		t.Fatalf("expected area 3, got %f", total)
	}
}

func TestDuplicateClosingPoint(t *testing.T) {
	verts := append(lShape(), lShape()[0]) // explicit closing vertex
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
	if math.Abs(float64(total-3)) > 1e-9 {
		t.Fatalf("expected area 3, got %f", total)
	}
}

func TestCollinearPoints(t *testing.T) {
	// Extra points split straight edges, including one nearly collinear
	// point to exercise near-degenerate handling.
	verts := []vec3.T{
		{0, 0, 0},
		{1, 0, 0},
		{2, 0, 0},
		{2, 1, 0},
		{1.5, 1, 1e-13}, // nearly collinear between (2,1) and (1,1)
		{1, 1, 0},
		{1, 2, 0},
		{0, 2, 0},
	}
	tris, err := Polygon(verts)
	if err != nil {
		t.Fatal(err)
	}
	var total float64
	for _, tri := range tris {
		total += triangleArea3D(verts, tri)
	}
	if math.Abs(float64(total-3)) > 1e-9 {
		t.Fatalf("expected area 3, got %f", total)
	}
}

// rotateToObliquePlane maps the XY-plane L-shape onto a tilted plane.
// u and v are orthonormal, so distances and areas are preserved.
func rotateToObliquePlane(verts []vec3.T) ([]vec3.T, vec3.T) {
	u := vec3.T{1, 0, 0}
	v := vec3.T{0, 0.6, 0.8}
	normal := vec3.Cross(&u, &v) // (0, -0.8, 0.6)
	moved := make([]vec3.T, len(verts))
	for i, p := range verts {
		moved[i] = vec3.T{
			p[0]*u[0] + p[1]*v[0],
			p[0]*u[1] + p[1]*v[1],
			p[0]*u[2] + p[1]*v[2],
		}
	}
	return moved, normal
}

func TestLShapeObliquePlane(t *testing.T) {
	flat := lShape()
	verts, normal := rotateToObliquePlane(flat)

	tris, err := Polygon(verts)
	if err != nil {
		t.Fatal(err)
	}
	if len(tris) != 4 {
		t.Fatalf("expected 4 triangles on the oblique plane, got %d", len(tris))
	}

	var total float64
	for _, tri := range tris {
		// The rotation preserves the counter-clockwise winding.
		if triangleArea3DSigned(verts, tri, &normal) <= 0 {
			t.Fatalf("triangle %v has wrong winding on the oblique plane", tri)
		}
		total += triangleArea3D(verts, tri)
	}
	if math.Abs(float64(total-3)) > 1e-9 {
		t.Fatalf("expected area 3 on the oblique plane, got %f", total)
	}
}

func TestRejectSelfIntersecting(t *testing.T) {
	// Bowtie quadrilateral: (0,0)->(1,1)->(1,0)->(0,1).
	bowtie := []vec3.T{
		{0, 0, 0},
		{1, 1, 0},
		{1, 0, 0},
		{0, 1, 0},
	}
	if _, err := Polygon(bowtie); err != ErrSelfIntersecting {
		t.Fatalf("expected ErrSelfIntersecting, got %v", err)
	}

	// Non-consecutive duplicate vertex.
	dup := []vec3.T{
		{0, 0, 0},
		{1, 0, 0},
		{1, 1, 0},
		{0.5, 0.5, 0},
		{0, 1, 0},
		{0.5, 0.5, 0},
	}
	if _, err := Polygon(dup); err != ErrSelfIntersecting {
		t.Fatalf("expected ErrSelfIntersecting for duplicate vertex, got %v", err)
	}
}

func TestRejectNonCoplanar(t *testing.T) {
	verts := lShape()
	verts[3][2] = 1 // lift one vertex out of the z=0 plane
	if _, err := Polygon(verts); err != ErrNonCoplanar {
		t.Fatalf("expected ErrNonCoplanar, got %v", err)
	}
}

func TestRejectZeroArea(t *testing.T) {
	collinear := []vec3.T{
		{0, 0, 0},
		{1, 1, 0},
		{2, 2, 0},
		{3, 3, 0},
	}
	if _, err := Polygon(collinear); err != ErrZeroArea {
		t.Fatalf("expected ErrZeroArea, got %v", err)
	}

	coincident := []vec3.T{
		{1, 1, 1},
		{1, 1, 1},
		{1, 1, 1},
	}
	if _, err := Polygon(coincident); err != ErrZeroArea {
		t.Fatalf("expected ErrZeroArea for coincident points, got %v", err)
	}
}

func TestRejectTooFewPoints(t *testing.T) {
	if _, err := Polygon([]vec3.T{{0, 0, 0}, {1, 0, 0}}); err != ErrNotEnoughPoints {
		t.Fatalf("expected ErrNotEnoughPoints, got %v", err)
	}
	if _, err := Polygon(nil); err != ErrNotEnoughPoints {
		t.Fatalf("expected ErrNotEnoughPoints, got %v", err)
	}
}

func TestTriangle(t *testing.T) {
	verts := []vec3.T{
		{0, 0, 0},
		{4, 0, 0},
		{0, 3, 0},
	}
	tris, err := Polygon(verts)
	if err != nil {
		t.Fatal(err)
	}
	if len(tris) != 1 {
		t.Fatalf("expected 1 triangle, got %d", len(tris))
	}
	if got := triangleArea3D(verts, tris[0]); math.Abs(float64(got-6)) > 1e-10 {
		t.Fatalf("expected area 6, got %f", got)
	}
}
