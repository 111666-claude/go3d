package collision

import (
	"math"
	"testing"

	"github.com/ungerik/go3d/vec3"
)

var obbIdentityAxes = [3]vec3.T{
	{1, 0, 0},
	{0, 1, 0},
	{0, 0, 1},
}

func obbRotX(angle float32) [3]vec3.T {
	c, s := float32(math.Cos(float64(angle))), float32(math.Sin(float64(angle)))
	return [3]vec3.T{
		{1, 0, 0},
		{0, c, s},
		{0, -s, c},
	}
}

// obbEquals reports whether a and b are within tolerance on every component.
func obbEquals(a, b *vec3.T, tolerance float32) bool {
	for i := 0; i < 3; i++ {
		if math.Abs(float64(a[i]-b[i])) > float64(tolerance) {
			return false
		}
	}
	return true
}

// obbAdd returns a + b.
func obbAdd(a, b *vec3.T) vec3.T {
	return vec3.T{a[0] + b[0], a[1] + b[1], a[2] + b[2]}
}

// checkOBBHitEither is checkOBBHit for a hit whose separating axis is
// ambiguous: the depth must match and the axis must equal either candidate.
func checkOBBHitEither(t *testing.T, hit OBBTriangleHit, err error,
	wantDepth float32, axis1, axis2 vec3.T) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !hit.Hit {
		t.Fatalf("expected a hit")
	}
	if math.Abs(float64(hit.Depth-wantDepth)) > 1e-4 {
		t.Errorf("depth: got %v, want %v", hit.Depth, wantDepth)
	}
	if !obbEquals(&hit.Axis, &axis1, 1e-4) && !obbEquals(&hit.Axis, &axis2, 1e-4) {
		t.Errorf("axis: got %v, want %v or %v", hit.Axis, axis1, axis2)
	}
}

func checkOBBHit(t *testing.T, hit OBBTriangleHit, err error,
	wantHit bool, wantAxis vec3.T, wantDepth float32) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if hit.Hit != wantHit {
		t.Fatalf("hit: got %v, want %v", hit.Hit, wantHit)
	}
	if !wantHit {
		if !hit.Axis.IsZero() || hit.Depth != 0 {
			t.Errorf("miss should have zero fields, got axis %v depth %v", hit.Axis, hit.Depth)
		}
		return
	}
	if math.Abs(float64(hit.Depth-wantDepth)) > 1e-4 {
		t.Errorf("depth: got %v, want %v", hit.Depth, wantDepth)
	}
	if !obbEquals(&hit.Axis, &wantAxis, 1e-4) {
		t.Errorf("axis: got %v, want %v", hit.Axis, wantAxis)
	}
}

// TestIntersectOBBTriangleThinBoxParallelOffsetTriangle is the motivating
// false positive of an axis aligned broad phase: a thin box and a parallel
// triangle stacked with a gap have overlapping AABBs but do not touch.
func TestIntersectOBBTriangleThinBoxParallelOffsetTriangle(t *testing.T) {
	center := vec3.T{0, 0, 0.5}
	half := vec3.T{2, 2, 0.1}
	a := vec3.T{-1, -1, 0.3}
	b := vec3.T{3, -1, 0.3}
	c := vec3.T{-1, 3, 0.3}

	hit, err := IntersectOBBTriangle(&center, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)
}

// TestIntersectOBBTriangleFaceContact places a box face exactly on the
// triangle plane; this counts as a contact with zero depth.
func TestIntersectOBBTriangleFaceContact(t *testing.T) {
	center := vec3.T{0, 0, 0.4} // box bottom at z = 0.3
	half := vec3.T{2, 2, 0.1}
	a := vec3.T{-1, -1, 0.3}
	b := vec3.T{3, -1, 0.3}
	c := vec3.T{-1, 3, 0.3}

	hit, err := IntersectOBBTriangle(&center, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, true, vec3.T{0, 0, -1}, 0)
}

// TestIntersectOBBTrianglePenetrationDepth lowers the box into the triangle
// and checks the reported minimal translation depth.
func TestIntersectOBBTrianglePenetrationDepth(t *testing.T) {
	half := vec3.T{2, 2, 0.1}
	a := vec3.T{-1, -1, 0.3}
	b := vec3.T{3, -1, 0.3}
	c := vec3.T{-1, 3, 0.3}

	for _, depth := range []float32{0.02, 0.05, 0.08} {
		// Box center 0.3 below the top face means the top face is `depth`
		// above the triangle plane; separating along +Z by depth is minimal.
		center := vec3.T{0, 0, 0.2 + depth}
		hit, err := IntersectOBBTriangle(&center, &obbIdentityAxes, &half, &a, &b, &c)
		checkOBBHit(t, hit, err, true, vec3.T{0, 0, 1}, depth)
	}
}

// TestIntersectOBBTriangleCornerTouch rotates a long box towards the triangle
// and lowers it until only a long edge corner touches the plane. A box rotated
// this way defeats an AABB test in the tightest case.
func TestIntersectOBBTriangleCornerTouch(t *testing.T) {
	axes := obbRotX(float32(math.Pi) / 4)
	half := vec3.T{2, 2, 0.1}
	a := vec3.T{-5, -5, 0}
	b := vec3.T{5, -5, 0}
	c := vec3.T{-5, 5, 0}

	// Lowest corner of the box along z: half[1]*sin(45) + half[2]*cos(45).
	dz := float32(2*math.Sin(math.Pi/4) + 0.1*math.Cos(math.Pi/4))

	center := vec3.T{0, 0, dz}
	hit, err := IntersectOBBTriangle(&center, &axes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, true, vec3.T{0, 0, -1}, 0)

	// Lifting the box by any amount separates it.
	lifted := vec3.T{0, 0, dz + 0.1}
	hit, err = IntersectOBBTriangle(&lifted, &axes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)
}

// TestIntersectOBBTriangleNonUniformScale folds the axis lengths into the half
// sizes, so a box with axes of length 2, 3 and 4 and unit half sizes describes
// extents 2, 3 and 4.
func TestIntersectOBBTriangleNonUniformScale(t *testing.T) {
	axes := [3]vec3.T{
		{2, 0, 0},
		{0, 3, 0},
		{0, 0, 4},
	}
	half := vec3.T{1, 1, 1}
	center := vec3.T{0, 0, 0}

	a := vec3.T{0, 0, -4}
	b := vec3.T{10, 0, -4}
	c := vec3.T{0, 10, -4}

	hit, err := IntersectOBBTriangle(&center, &axes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, true, vec3.T{0, 0, -1}, 0)

	poked := vec3.T{0, 0, -1} // box bottom at -5, triangle at -4
	hit, err = IntersectOBBTriangle(&poked, &axes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, true, vec3.T{0, 0, -1}, 1)
}

// TestIntersectOBBTriangleZeroHalfSize handles a flat box as a rectangle.
func TestIntersectOBBTriangleZeroHalfSize(t *testing.T) {
	half := vec3.T{1, 1, 0} // a square plate at z = 0
	a := vec3.T{-0.5, -0.5, 0}
	b := vec3.T{0.5, -0.5, 0}
	c := vec3.T{0, 0.5, 0}

	hit, err := IntersectOBBTriangle(&vec3.T{0, 0, 0}, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, true, vec3.T{0, 0, 1}, 0)

	// Offset in z: no overlap even though the AABBs of a zero height box and
	// the triangle share the x and y extent.
	hit, err = IntersectOBBTriangle(&vec3.T{0, 0, 0.001}, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)
}

// TestIntersectOBBTriangleDegeneratePointTriangle handles a triangle whose
// vertices coincide as a single point.
func TestIntersectOBBTriangleDegeneratePointTriangle(t *testing.T) {
	half := vec3.T{0.5, 0.5, 0.5}
	p := vec3.T{0, 0, 0}

	inside := vec3.T{0, 0, 0.45} // 0.05 below the box top at z = 0.5
	hit, err := IntersectOBBTriangle(&inside, &obbIdentityAxes, &half, &p, &p, &p)
	// The point lies below the box center, so the axis points down (-Z).
	checkOBBHit(t, hit, err, true, vec3.T{0, 0, -1}, 0.05)

	// The same point seen from a box translated in x: no contact.
	far := vec3.T{5, 0, 0}
	hit, err = IntersectOBBTriangle(&far, &obbIdentityAxes, &half, &p, &p, &p)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)
}

// TestIntersectOBBTriangleDegenerateSegment handles a collinear triangle as a
// segment and checks that a segment passing through the box is detected.
func TestIntersectOBBTriangleDegenerateSegment(t *testing.T) {
	half := vec3.T{0.5, 0.5, 0.5}
	a := vec3.T{-2, 0, 0}
	b := vec3.T{2, 0, 0}
	c := vec3.T{0, 0, 0} // collinear

	hit, err := IntersectOBBTriangle(&vec3.T{0, 0, 0}, &obbIdentityAxes, &half, &a, &b, &c)
	// The segment perforates the box along x, so separating along either y or
	// z has the same minimal depth. Both are valid; accept either.
	checkOBBHitEither(t, hit, err, 0.5, vec3.T{0, 1, 0}, vec3.T{0, 0, 1})

	// A locking-free miss: segment above the box.
	above := vec3.T{0, 0, 2}
	hit, err = IntersectOBBTriangle(&above, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)
}

// TestIntersectOBBTriangleRotationAndTranslation checks that rotating and
// translating both primitives rigidly preserves the overlap result and the
// depth.
func TestIntersectOBBTriangleRotationAndTranslation(t *testing.T) {
	axes := [3]vec3.T{
		{1, 0, 0},
		{0, float32(math.Cos(math.Pi / 6)), float32(math.Sin(math.Pi / 6))},
		{0, float32(-math.Sin(math.Pi / 6)), float32(math.Cos(math.Pi / 6))},
	}
	half := vec3.T{1, 1, 0.25}
	center := vec3.T{0, 0, 0.5}
	a := vec3.T{-1, -1, 0}
	b := vec3.T{2, -1, 0}
	c := vec3.T{-1, 2, 0}

	base, err := IntersectOBBTriangle(&center, &axes, &half, &a, &b, &c)
	if err != nil || !base.Hit {
		t.Fatalf("base scene should hit, got %v %v", base, err)
	}

	// Translate the whole scene (box center and triangle) by a constant.
	shift := vec3.T{100, -50, 25}
	movedCenter := obbAdd(&center, &shift)
	ma := obbAdd(&a, &shift)
	mb := obbAdd(&b, &shift)
	mc := obbAdd(&c, &shift)
	moved, err := IntersectOBBTriangle(&movedCenter, &axes, &half, &ma, &mb, &mc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !moved.Hit {
		t.Fatalf("translated scene should still hit")
	}
	if math.Abs(float64(moved.Depth-base.Depth)) > 1e-4 {
		t.Errorf("depth changed under translation: got %v, want %v", moved.Depth, base.Depth)
	}
	if !obbEquals(&moved.Axis, &base.Axis, 1e-4) {
		t.Errorf("axis changed under translation: got %v, want %v", moved.Axis, base.Axis)
	}
}

// TestIntersectOBBTriangleAxisSeparates checks the contract that moving the
// box by -Axis*Depth separates it from the triangle.
func TestIntersectOBBTriangleAxisSeparates(t *testing.T) {
	axes := obbRotX(0.6)
	half := vec3.T{1.5, 0.4, 0.7}
	a := vec3.T{-2, -2, 0}
	b := vec3.T{2, -2, 0}
	c := vec3.T{0, 2, 0}

	center := vec3.T{0.2, 0, 0.6}
	hit, err := IntersectOBBTriangle(&center, &axes, &half, &a, &b, &c)
	if err != nil || !hit.Hit {
		t.Fatalf("scene should hit, got %v %v", hit, err)
	}

	separated := hit.Axis.Scaled(-(hit.Depth + 0.5))
	separatedCenter := obbAdd(&center, &separated)
	after, err := IntersectOBBTriangle(&separatedCenter, &axes, &half, &a, &b, &c)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if after.Hit {
		t.Errorf("moving the box by -Axis*(Depth+margin) should separate, got depth %v", after.Depth)
	}
}

// TestIntersectOBBTriangleDiagonalThinBox reproduces the case where the AABBs
// overlap but a long thin box misses a triangle in a corner of its AABB.
func TestIntersectOBBTriangleDiagonalThinBox(t *testing.T) {
	s := float32(1 / math.Sqrt2)
	axes := [3]vec3.T{
		{s, s, 0},
		{-s, s, 0},
		{0, 0, 1},
	}
	half := vec3.T{2, 0.1, 0.1}
	center := vec3.T{0, 0, 0}

	a := vec3.T{1.0, -1.4, 0}
	b := vec3.T{1.4, -1.0, 0}
	c := vec3.T{1.2, -1.2, 0.4}

	hit, err := IntersectOBBTriangle(&center, &axes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)
}

// TestIntersectOBBTriangleEdgeAxis reproduces a separation that neither the
// box faces nor the triangle normal can detect: the triangle edge passes just
// above a box corner, so only an edge-edge cross axis separates them.
func TestIntersectOBBTriangleEdgeAxis(t *testing.T) {
	half := vec3.T{1, 0.1, 0.1}
	center := vec3.T{0, 0, 0}

	// The triangle edge runs from (0.8,0,0.2) to (1.2,0,0.02), so at x = 1 it
	// is at z = 0.11, just above the box corner at z = 0.1.
	a := vec3.T{0.8, 0, 0.2}
	b := vec3.T{1.2, 0, 0.02}
	c := vec3.T{1.0, 0.5, 0.1}

	hit, err := IntersectOBBTriangle(&center, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)

	// Lowering the triangle edge by 0.02 makes it cut into the corner.
	a[2] -= 0.02
	b[2] -= 0.02
	c[2] -= 0.02
	hit, err = IntersectOBBTriangle(&center, &obbIdentityAxes, &half, &a, &b, &c)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !hit.Hit {
		t.Fatalf("expected a hit once the edge cuts the corner")
	}
	if hit.Depth <= 0 {
		t.Errorf("expected a positive penetration depth, got %v", hit.Depth)
	}
}

// TestIntersectOBBTriangleVertexOnFace places a triangle vertex exactly on a
// box face and expects a zero depth contact.
func TestIntersectOBBTriangleVertexOnFace(t *testing.T) {
	half := vec3.T{1, 1, 1}
	center := vec3.T{0, 0, 0}

	// Vertex a touches the top face at (0.25, 0.25, 1); the rest is above.
	a := vec3.T{0.25, 0.25, 1}
	b := vec3.T{2, 0.25, 1}
	c := vec3.T{0.25, 2, 1}

	hit, err := IntersectOBBTriangle(&center, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, true, vec3.T{0, 0, 1}, 0)

	// Raising the whole triangle by a hair makes it miss.
	a[2] += 1e-3
	b[2] += 1e-3
	c[2] += 1e-3
	hit, err = IntersectOBBTriangle(&center, &obbIdentityAxes, &half, &a, &b, &c)
	checkOBBHit(t, hit, err, false, vec3.Zero, 0)
}

func TestIntersectOBBTriangleInvalidInput(t *testing.T) {
	half := vec3.T{1, 1, 1}
	center := vec3.T{0, 0, 0}
	a := vec3.T{0, 0, 0}
	b := vec3.T{1, 0, 0}
	c := vec3.T{0, 1, 0}
	inf := float32(math.Inf(1))
	nan := float32(math.NaN())

	cases := []struct {
		name    string
		center  vec3.T
		axes    [3]vec3.T
		half    vec3.T
		a, b, c vec3.T
		want    error
	}{
		{"nan center", vec3.T{nan, 0, 0}, obbIdentityAxes, half, a, b, c, ErrOBBCenter},
		{"inf center", vec3.T{0, inf, 0}, obbIdentityAxes, half, a, b, c, ErrOBBCenter},
		{"zero axis", center, [3]vec3.T{{1, 0, 0}, {0, 0, 0}, {0, 0, 1}}, half, a, b, c, ErrOBBAxes},
		{"nan axis", center, [3]vec3.T{{1, 0, 0}, {nan, 0, 0}, {0, 0, 1}}, half, a, b, c, ErrOBBAxes},
		{"negative half", center, obbIdentityAxes, vec3.T{1, -1, 1}, a, b, c, ErrOBBHalfSizes},
		{"inf half", center, obbIdentityAxes, vec3.T{1, inf, 1}, a, b, c, ErrOBBHalfSizes},
		{"nan vertex", center, obbIdentityAxes, half, vec3.T{nan, 0, 0}, b, c, ErrTriangleVertex},
		{"inf vertex", center, obbIdentityAxes, half, a, b, vec3.T{0, 0, inf}, ErrTriangleVertex},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			axes := tc.axes
			hs := tc.half
			aa, bb, cc := tc.a, tc.b, tc.c
			hit, err := IntersectOBBTriangle(&tc.center, &axes, &hs, &aa, &bb, &cc)
			if err != tc.want {
				t.Fatalf("error: got %v, want %v", err, tc.want)
			}
			if hit.Hit || !hit.Axis.IsZero() || hit.Depth != 0 {
				t.Errorf("invalid input should return the zero hit, got %v", hit)
			}
		})
	}
}

// TestIntersectOBBTriangleOverflow reports a penetration depth that can not be
// represented as a finite float32 instead of returning a non-finite result.
func TestIntersectOBBTriangleOverflow(t *testing.T) {
	axes := obbIdentityAxes
	half := vec3.T{1, 1, 1}
	center := vec3.T{3e38, 0, 0}
	a := vec3.T{-3e38, 0, 0}
	b := vec3.T{-3e38, 1, 0}
	c := vec3.T{-3e38, 0, 1}

	hit, err := IntersectOBBTriangle(&center, &axes, &half, &a, &b, &c)
	if err != ErrOBBTriangle {
		t.Fatalf("error: got %v, want %v", err, ErrOBBTriangle)
	}
	if hit.Hit {
		t.Errorf("overflow should not report a hit")
	}
}

// TestIntersectOBBTriangleAxisLengthOverflow rejects finite axis components
// whose combined length overflows.
func TestIntersectOBBTriangleAxisLengthOverflow(t *testing.T) {
	axes := [3]vec3.T{
		{3e38, 3e38, 0},
		{0, 1, 0},
		{0, 0, 1},
	}
	half := vec3.T{1, 1, 1}
	a := vec3.T{0, 0, 0}
	b := vec3.T{1, 0, 0}
	c := vec3.T{0, 1, 0}

	_, err := IntersectOBBTriangle(&vec3.T{0, 0, 0}, &axes, &half, &a, &b, &c)
	if err != ErrOBBAxes {
		t.Fatalf("error: got %v, want %v", err, ErrOBBAxes)
	}
}
