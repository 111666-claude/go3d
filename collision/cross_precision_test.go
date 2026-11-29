package collision_test

import (
	"math"
	"testing"

	collision32 "github.com/ungerik/go3d/collision"
	collision64 "github.com/ungerik/go3d/float64/collision"
	vec364 "github.com/ungerik/go3d/float64/vec3"
	vec3 "github.com/ungerik/go3d/vec3"
)

// rotationAboutZ returns three orthonormal axes rotated by angle around Z.
func rotationAboutZ32(angle float64) [3]vec3.T {
	c := float32(math.Cos(angle))
	s := float32(math.Sin(angle))
	return [3]vec3.T{
		{c, s, 0},
		{-s, c, 0},
		{0, 0, 1},
	}
}

func rotationAboutZ64(angle float64) [3]vec364.T {
	c := math.Cos(angle)
	s := math.Sin(angle)
	return [3]vec364.T{
		{c, s, 0},
		{-s, c, 0},
		{0, 0, 1},
	}
}

// TestOBBTriangleFloat32Float64Agree checks that the two precisions report the
// same hit/miss decision and agree on depth and axis within a tolerance, for a
// range of gaps, box rotations and non-uniform scales.
func TestOBBTriangleFloat32Float64Agree(t *testing.T) {
	const agreement = 2e-4

	type scene struct {
		center    [3]float64
		halfSizes [3]float64
		rotation  float64
		triangle  [3][3]float64
	}

	scenes := []scene{
		// Parallel face exactly touching.
		{
			center:    [3]float64{0, 0, 1},
			halfSizes: [3]float64{2, 1, 0.5},
			rotation:  0,
			triangle:  [3][3]float64{{-2, -2, 0}, {3, -2, 0}, {-2, 3, 0}},
		},
		// Same scene with a small gap: both must miss.
		{
			center:    [3]float64{0, 0, 1.1},
			halfSizes: [3]float64{2, 1, 0.5},
			rotation:  0,
			triangle:  [3][3]float64{{-2, -2, 0}, {3, -2, 0}, {-2, 3, 0}},
		},
		// Small penetration.
		{
			center:    [3]float64{0, 0, 0.95},
			halfSizes: [3]float64{2, 1, 0.5},
			rotation:  0,
			triangle:  [3][3]float64{{-2, -2, 0}, {3, -2, 0}, {-2, 3, 0}},
		},
		// Rotated box with non-uniform scale touching a corner.
		{
			center:    [3]float64{0, 0, 1.35},
			halfSizes: [3]float64{1.5, 0.6, 0.3},
			rotation:  0.5,
			triangle:  [3][3]float64{{-2, -2, 0}, {2, -2, 0}, {0, 2, 0}},
		},
		// Rotated box slightly penetrating.
		{
			center:    [3]float64{0, 0, 1.2},
			halfSizes: [3]float64{1.5, 0.6, 0.3},
			rotation:  0.5,
			triangle:  [3][3]float64{{-2, -2, 0}, {2, -2, 0}, {0, 2, 0}},
		},
		// Clear miss after translating the box away.
		{
			center:    [3]float64{5, 5, 0},
			halfSizes: [3]float64{1, 1, 1},
			rotation:  0.9,
			triangle:  [3][3]float64{{-2, -2, 0}, {2, -2, 0}, {0, 2, 0}},
		},
	}

	for i, s := range scenes {
		axes32 := rotationAboutZ32(s.rotation)
		axes64 := rotationAboutZ64(s.rotation)

		var center32 vec3.T
		var center64 vec364.T
		for k := 0; k < 3; k++ {
			center32[k] = float32(s.center[k])
			center64[k] = s.center[k]
		}
		var half32 vec3.T
		var half64 vec364.T
		for k := 0; k < 3; k++ {
			half32[k] = float32(s.halfSizes[k])
			half64[k] = s.halfSizes[k]
		}
		var a32, b32, c32 vec3.T
		var a64, b64, c64 vec364.T
		for k := 0; k < 3; k++ {
			a32[k] = float32(s.triangle[0][k])
			b32[k] = float32(s.triangle[1][k])
			c32[k] = float32(s.triangle[2][k])
			a64[k] = s.triangle[0][k]
			b64[k] = s.triangle[1][k]
			c64[k] = s.triangle[2][k]
		}

		hit32, err32 := collision32.IntersectOBBTriangle(&center32, &axes32, &half32, &a32, &b32, &c32)
		hit64, err64 := collision64.IntersectOBBTriangle(&center64, &axes64, &half64, &a64, &b64, &c64)
		if err32 != nil || err64 != nil {
			t.Fatalf("scene %d: unexpected errors: %v, %v", i, err32, err64)
		}
		if hit32.Hit != hit64.Hit {
			t.Fatalf("scene %d: hit mismatch: float32=%v float64=%v", i, hit32.Hit, hit64.Hit)
		}
		if !hit32.Hit {
			continue
		}
		if math.Abs(float64(hit32.Depth)-hit64.Depth) > agreement {
			t.Errorf("scene %d: depth mismatch: float32=%v float64=%v", i, hit32.Depth, hit64.Depth)
		}
		for k := 0; k < 3; k++ {
			if math.Abs(float64(hit32.Axis[k])-hit64.Axis[k]) > agreement {
				t.Errorf("scene %d: axis component %d mismatch: float32=%v float64=%v",
					i, k, hit32.Axis[k], hit64.Axis[k])
			}
		}
	}
}
