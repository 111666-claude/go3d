package attitude

import (
	"errors"
	"math"
	"testing"

	"github.com/ungerik/go3d/float64/quaternion"
	"github.com/ungerik/go3d/float64/vec3"
)

const testEps = 1e-12

// ident returns the identity orientation. It is a variable so tests can pass
// its address to the builders.
var ident = quaternion.Ident

// testQuatEqual fails unless got equals want, or is the negation of want, which
// describes the same attitude.
func testQuatEqual(t *testing.T, got, want quaternion.T) {
	t.Helper()
	same := true
	negated := true
	for i := 0; i < 4; i++ {
		if math.Abs(got[i]-want[i]) > testEps {
			same = false
		}
		if math.Abs(got[i]+want[i]) > testEps {
			negated = false
		}
	}
	if !same && !negated {
		t.Fatalf("quaternion %v is not equal to %v (up to sign)", got, want)
	}
}

// testQuatExact fails unless got equals want component for component.
func testQuatExact(t *testing.T, got, want quaternion.T) {
	t.Helper()
	if got != want {
		t.Fatalf("quaternion %v is not exactly %v", got, want)
	}
}

// testQuatClose fails unless every component differs by at most eps from a
// quaternion that describes the same attitude as want.
func testQuatClose(t *testing.T, got, want quaternion.T, eps float64) {
	t.Helper()
	same := true
	negated := true
	for i := 0; i < 4; i++ {
		if math.Abs(got[i]-want[i]) > eps {
			same = false
		}
		if math.Abs(got[i]+want[i]) > eps {
			negated = false
		}
	}
	if !same && !negated {
		t.Fatalf("quaternion %v differs from %v (up to sign)", got, want)
	}
}

func requireUnit(t *testing.T, q quaternion.T) {
	t.Helper()
	if math.Abs(q.Norm()-1) > 1e-12 {
		t.Fatalf("quaternion %v is not unit length (norm %v)", q, q.Norm())
	}
}

func requireXToY(t *testing.T, traj *T, at float64) {
	t.Helper()
	q := traj.At(at)
	rotated := q.RotatedVec3(&vec3.UnitX)
	if math.Abs(rotated[0]) > testEps ||
		math.Abs(rotated[1]-1) > testEps ||
		math.Abs(rotated[2]) > testEps {
		t.Fatalf("At(%v): X axis rotated to %v, want Y axis", at, rotated)
	}
}

func mustIntervals(t *testing.T, initial *quaternion.T, intervals []Interval) T {
	t.Helper()
	traj, err := FromIntervals(initial, intervals)
	if err != nil {
		t.Fatalf("FromIntervals: %v", err)
	}
	return traj
}

func mustSamples(t *testing.T, initial *quaternion.T, samples []Sample) T {
	t.Helper()
	traj, err := FromSamples(initial, samples)
	if err != nil {
		t.Fatalf("FromSamples: %v", err)
	}
	return traj
}

// TestZRotationTurnsXIntoY covers the reference scenario: starting at identity,
// half a second at pi rad/s around Z is a quarter turn and X ends up on Y.
func TestZRotationTurnsXIntoY(t *testing.T) {
	traj := mustIntervals(t, &ident, []Interval{{
		Start:           0,
		End:             0.5,
		AngularVelocity: vec3.T{0, 0, math.Pi},
	}})
	testQuatEqual(t, traj.At(0.25), quaternion.FromZAxisAngle(math.Pi/4))
	requireXToY(t, &traj, 0.5)
	testQuatEqual(t, traj.At(0.5), quaternion.FromZAxisAngle(math.Pi/2))
	requireUnit(t, traj.At(0.1))
	requireUnit(t, traj.At(0.5))
}

// TestAtClampsOutsideSpan verifies that queries outside the covered time span
// return the initial and final attitude.
func TestAtClampsOutsideSpan(t *testing.T) {
	traj := mustIntervals(t, &ident, []Interval{
		{Start: 1, End: 1.5, AngularVelocity: vec3.T{0, 0, math.Pi}},
	})
	if traj.Start() != 1 || traj.End() != 1.5 || traj.Duration() != 0.5 {
		t.Fatalf("span = [%v, %v) duration %v, want [1, 1.5) duration 0.5", traj.Start(), traj.End(), traj.Duration())
	}
	if got, want := traj.At(0.5), traj.Initial(); got != want {
		t.Fatalf("At before start = %v, want initial %v", got, want)
	}
	requireXToY(t, &traj, 1.5)
	requireXToY(t, &traj, 100)
}

// TestQAndMinusQProduceSameTrajectory checks that the initial quaternion's sign
// does not matter; both signs are canonicalized to the same trajectory.
func TestQAndMinusQProduceSameTrajectory(t *testing.T) {
	initial := quaternion.FromAxisAngle(&vec3.T{1, 1, 0}, 0.7)
	negated := initial.Negated()
	intervals := []Interval{
		{Start: 0, End: 1, AngularVelocity: vec3.T{0.3, -0.2, 1.1}},
		{Start: 1, End: 2, AngularVelocity: vec3.T{-0.5, 0.4, 0}},
	}
	a := mustIntervals(t, &initial, intervals)
	b := mustIntervals(t, &negated, intervals)
	testQuatExact(t, b.Initial(), a.Initial())
	for _, at := range []float64{-1, 0, 0.25, 0.5, 1, 1.5, 2, 3} {
		testQuatExact(t, b.At(at), a.At(at))
	}
}

// TestNonUnitInitialIsNormalized checks normalization of non-unit input,
// including scales that would overflow when squared directly.
func TestNonUnitInitialIsNormalized(t *testing.T) {
	tests := []struct {
		name    string
		initial quaternion.T
		want    quaternion.T
	}{
		{"integer", quaternion.T{0, 0, 0, 2}, quaternion.Ident},
		{"scaled identity", quaternion.T{0, 0, 0, -2}, quaternion.Ident},
		{"small scale", quaternion.T{0, 0, 0, 1e-300}, quaternion.Ident},
		{"large scale", quaternion.T{0, 0, 0, 1e300}, quaternion.Ident},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			initial := tt.initial
			traj := mustIntervals(t, &initial, []Interval{{
				Start: 0, End: 1, AngularVelocity: vec3.T{0, 0, math.Pi},
			}})
			requireUnit(t, traj.Initial())
			testQuatEqual(t, traj.Initial(), tt.want)
			requireUnit(t, traj.At(0.5))
		})
	}
}

// TestZeroAngularVelocityHoldsOrientation checks that a zero angular velocity
// interval does not change the attitude.
func TestZeroAngularVelocityHoldsOrientation(t *testing.T) {
	initial := quaternion.FromZAxisAngle(1.2)
	traj := mustIntervals(t, &initial, []Interval{
		{Start: 0, End: 1, AngularVelocity: vec3.Zero},
		{Start: 1, End: 2, AngularVelocity: vec3.T{0.5, 0, 0}},
	})
	want := quaternion.FromZAxisAngle(1.2)
	testQuatEqual(t, traj.At(0), want)
	testQuatEqual(t, traj.At(0.5), want)
	testQuatEqual(t, traj.At(1), want)
	if got := traj.AngularVelocityAt(0.5); got != vec3.Zero {
		t.Fatalf("AngularVelocityAt in zero interval = %v, want zero", got)
	}
}

// TestIntervalsJoinAtBoundaries verifies that adjacent intervals share their
// boundary attitude and that a trajectory rebuilt from it continues identically.
func TestIntervalsJoinAtBoundaries(t *testing.T) {
	traj := mustIntervals(t, &ident, []Interval{
		{Start: 0, End: 0.5, AngularVelocity: vec3.T{1, 0, 0}},
		{Start: 0.5, End: 1.5, AngularVelocity: vec3.T{0, 2, 0}},
		{Start: 1.5, End: 2, AngularVelocity: vec3.T{0, 0, -3}},
	})
	requireUnit(t, traj.At(0.5))
	requireUnit(t, traj.At(1.5))
	for _, boundary := range []float64{0.5, 1.5} {
		iv, ok := traj.IntervalAt(boundary)
		if !ok || iv.Start != boundary {
			t.Fatalf("IntervalAt(%v) = %v, %v, want the interval starting there", boundary, iv, ok)
		}
	}
	boundary := traj.At(0.5)
	mid := mustIntervals(t, &boundary, []Interval{
		{Start: 0.5, End: 1.5, AngularVelocity: vec3.T{0, 2, 0}},
		{Start: 1.5, End: 2, AngularVelocity: vec3.T{0, 0, -3}},
	})
	for _, at := range []float64{0.5, 0.75, 1.0, 1.5, 1.75, 2} {
		testQuatClose(t, mid.At(at), traj.At(at), 1e-11)
	}
}

// TestRotationOrderMatters checks that local angular velocities are composed in
// time order and that X then Z differs from Z then X.
func TestRotationOrderMatters(t *testing.T) {
	first := mustSamples(t, &ident, []Sample{
		{Time: 0, AngularVelocity: vec3.T{1, 0, 0}},
		{Time: 0.5, AngularVelocity: vec3.T{0, 0, 1}},
		{Time: 1, AngularVelocity: vec3.Zero},
	})
	reversed := mustSamples(t, &ident, []Sample{
		{Time: 0, AngularVelocity: vec3.T{0, 0, 1}},
		{Time: 0.5, AngularVelocity: vec3.T{1, 0, 0}},
		{Time: 1, AngularVelocity: vec3.Zero},
	})
	if first.At(1) == reversed.At(1) {
		t.Fatalf("X then Z and Z then X produced the same orientation %v", first.At(1))
	}
	qx := quaternion.FromXAxisAngle(0.5)
	qz := quaternion.FromZAxisAngle(0.5)
	want := quaternion.Mul(&qx, &qz)
	wantReversed := quaternion.Mul(&qz, &qx)
	testQuatClose(t, first.At(1), want, 1e-12)
	testQuatClose(t, reversed.At(1), wantReversed, 1e-12)
	if dot := quaternion.Dot(&want, &wantReversed); math.Abs(dot) < 0.5 {
		t.Fatalf("test setup: qX*qZ and qZ*qX are too similar to tell apart")
	}
}

// TestSamplesBuilderMatchesIntervals checks that FromSamples produces exactly
// the interval form with a final, unused sample.
func TestSamplesBuilderMatchesIntervals(t *testing.T) {
	samples := []Sample{
		{Time: 0, AngularVelocity: vec3.T{0.2, 0.5, -0.1}},
		{Time: 0.4, AngularVelocity: vec3.Zero},
		{Time: 0.9, AngularVelocity: vec3.T{1, -1, 0}},
		{Time: 1.5, AngularVelocity: vec3.Zero},
	}
	intervals := []Interval{
		{Start: 0, End: 0.4, AngularVelocity: vec3.T{0.2, 0.5, -0.1}},
		{Start: 0.4, End: 0.9, AngularVelocity: vec3.Zero},
		{Start: 0.9, End: 1.5, AngularVelocity: vec3.T{1, -1, 0}},
	}
	fromSamples := mustSamples(t, &ident, samples)
	fromIntervals := mustIntervals(t, &ident, intervals)
	if fromSamples.NumIntervals() != 3 || fromSamples.End() != 1.5 {
		t.Fatalf("samples trajectory has %d intervals ending at %v, want 3 ending at 1.5",
			fromSamples.NumIntervals(), fromSamples.End())
	}
	for _, at := range []float64{-1, 0, 0.2, 0.4, 0.6, 0.9, 1.2, 1.5, 2} {
		testQuatExact(t, fromSamples.At(at), fromIntervals.At(at))
	}
	if got, want := fromSamples.AngularVelocityAt(1.2), (vec3.T{1, -1, 0}); got != want {
		t.Fatalf("AngularVelocityAt(1.2) = %v, want %v", got, want)
	}
	if got := fromSamples.AngularVelocityAt(1.5); got != vec3.Zero {
		t.Fatalf("AngularVelocityAt(end) = %v, want zero", got)
	}
}

// TestGapsHoldOrientation checks the handling of gaps in the interval list.
func TestGapsHoldOrientation(t *testing.T) {
	traj := mustIntervals(t, &ident, []Interval{
		{Start: 0, End: 0.5, AngularVelocity: vec3.T{0, 0, math.Pi}},
		{Start: 1, End: 2, AngularVelocity: vec3.Zero},
	})
	wantQuarter := quaternion.FromZAxisAngle(math.Pi / 2)
	testQuatEqual(t, traj.At(0.5), wantQuarter)
	testQuatEqual(t, traj.At(0.75), wantQuarter)
	testQuatEqual(t, traj.At(0.999), wantQuarter)
	testQuatEqual(t, traj.At(1), wantQuarter)
	if got, want := traj.At(0.75), traj.At(0.5); got != want {
		t.Fatalf("gap attitude %v is not the boundary attitude %v", got, want)
	}
	if _, ok := traj.IntervalAt(0.75); ok {
		t.Fatalf("IntervalAt(0.75) reported an interval inside a gap")
	}
	if _, ok := traj.IntervalAt(0.5); ok {
		t.Fatalf("IntervalAt(0.5) reported an interval at the end of a half-open interval")
	}
	if iv, ok := traj.IntervalAt(1); !ok || iv.Start != 1 || iv.End != 2 {
		t.Fatalf("IntervalAt(1) = %v, %v, want the interval starting at 1", iv, ok)
	}
	if got := traj.AngularVelocityAt(0.75); got != vec3.Zero {
		t.Fatalf("AngularVelocityAt in gap = %v, want zero", got)
	}
}

// TestAnglesWrapAcrossTwoPi checks that rotations are not wrapped to the
// shortest arc.
func TestAnglesWrapAcrossTwoPi(t *testing.T) {
	traj := mustIntervals(t, &ident, []Interval{{
		Start: 0, End: 4, AngularVelocity: vec3.T{0, 0, math.Pi},
	}})
	testQuatEqual(t, traj.At(2), quaternion.Ident)
	requireUnit(t, traj.At(2))
	testQuatEqual(t, traj.At(4), quaternion.Ident)
	q := traj.At(1)
	xNeg := q.RotatedVec3(&vec3.UnitX)
	if math.Abs(xNeg[0]+1) > testEps || math.Abs(xNeg[1]) > testEps {
		t.Fatalf("after half a turn X axis is %v, want -X", xNeg)
	}
}

// TestUnorderedAndDuplicateSamples covers duplicate, reversed and unordered
// times.
func TestUnorderedAndDuplicateSamples(t *testing.T) {
	tests := []struct {
		name    string
		samples []Sample
		want    error
	}{
		{"none", nil, ErrNoSamples},
		{"one", []Sample{{Time: 0, AngularVelocity: vec3.Zero}}, ErrNoSamples},
		{"duplicate time", []Sample{
			{Time: 0, AngularVelocity: vec3.Zero},
			{Time: 0, AngularVelocity: vec3.Zero},
		}, ErrTimeOrder},
		{"reversed times", []Sample{
			{Time: 1, AngularVelocity: vec3.Zero},
			{Time: 0, AngularVelocity: vec3.Zero},
		}, ErrTimeOrder},
		{"unordered middle", []Sample{
			{Time: 0, AngularVelocity: vec3.Zero},
			{Time: 2, AngularVelocity: vec3.Zero},
			{Time: 1, AngularVelocity: vec3.Zero},
		}, ErrTimeOrder},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := FromSamples(&ident, tt.samples)
			if !errors.Is(err, tt.want) {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
		})
	}
}

// TestInvalidInitialQuaternion covers zero and non-finite initial quaternions.
func TestInvalidInitialQuaternion(t *testing.T) {
	good := []Interval{{Start: 0, End: 1, AngularVelocity: vec3.Zero}}
	tests := map[string]quaternion.T{
		"zero":              {},
		"nan":               {math.NaN(), 0, 0, 1},
		"positive infinity": {math.Inf(1), 0, 0, 1},
		"negative infinity": {0, 0, 0, math.Inf(-1)},
	}
	for name, initial := range tests {
		t.Run(name, func(t *testing.T) {
			q := initial
			_, err := FromIntervals(&q, good)
			if !errors.Is(err, ErrNonFinite) && !errors.Is(err, ErrZeroQuaternion) {
				t.Fatalf("initial quaternion %v: err = %v, want ErrNonFinite or ErrZeroQuaternion", q, err)
			}
		})
	}
}

// TestRejectsInvalidIntervals covers empty lists, reversed and zero-length
// intervals, overlaps and non-finite values.
func TestRejectsInvalidIntervals(t *testing.T) {
	tests := []struct {
		name      string
		intervals []Interval
		want      error
	}{
		{"empty", nil, ErrNoIntervals},
		{"zero duration", []Interval{{Start: 1, End: 1, AngularVelocity: vec3.Zero}}, ErrIntervalRange},
		{"reversed duration", []Interval{{Start: 2, End: 1, AngularVelocity: vec3.Zero}}, ErrIntervalRange},
		{"overlap", []Interval{
			{Start: 0, End: 2, AngularVelocity: vec3.Zero},
			{Start: 1, End: 3, AngularVelocity: vec3.Zero},
		}, ErrTimeOrder},
		{"duplicate start", []Interval{
			{Start: 0, End: 1, AngularVelocity: vec3.Zero},
			{Start: 0, End: 2, AngularVelocity: vec3.Zero},
		}, ErrTimeOrder},
		{"zero length at duplicate time", []Interval{
			{Start: 0, End: 1, AngularVelocity: vec3.Zero},
			{Start: 1, End: 2, AngularVelocity: vec3.Zero},
			{Start: 2, End: 2, AngularVelocity: vec3.Zero},
		}, ErrIntervalRange},
		{"nan start", []Interval{{Start: math.NaN(), End: 1, AngularVelocity: vec3.Zero}}, ErrNonFinite},
		{"inf end", []Interval{{Start: 0, End: math.Inf(1), AngularVelocity: vec3.Zero}}, ErrNonFinite},
		{"nan omega", []Interval{{Start: 0, End: 1, AngularVelocity: vec3.T{math.NaN(), 0, 0}}}, ErrNonFinite},
		{"inf omega", []Interval{{Start: 0, End: 1, AngularVelocity: vec3.T{0, math.Inf(1), 0}}}, ErrNonFinite},
		{"overflowing angle", []Interval{{Start: 0, End: math.MaxFloat64, AngularVelocity: vec3.T{0, 0, math.MaxFloat64}}}, ErrNonFinite},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := FromIntervals(&ident, tt.intervals)
			if !errors.Is(err, tt.want) {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
		})
	}
}

// TestRejectsInvalidSamples covers non-finite sample values, including the
// unused angular velocity of the last sample.
func TestRejectsInvalidSamples(t *testing.T) {
	tests := []struct {
		name    string
		samples []Sample
		want    error
	}{
		{"nan time", []Sample{
			{Time: math.NaN(), AngularVelocity: vec3.Zero},
			{Time: 1, AngularVelocity: vec3.Zero},
		}, ErrNonFinite},
		{"inf time", []Sample{
			{Time: 0, AngularVelocity: vec3.Zero},
			{Time: math.Inf(1), AngularVelocity: vec3.Zero},
		}, ErrNonFinite},
		{"nan last omega", []Sample{
			{Time: 0, AngularVelocity: vec3.Zero},
			{Time: 1, AngularVelocity: vec3.T{math.NaN(), 0, 0}},
		}, ErrNonFinite},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := FromSamples(&ident, tt.samples)
			if !errors.Is(err, tt.want) {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
		})
	}
}

// TestNonFiniteQuery checks that non-finite query times return a zero
// quaternion and report no interval.
func TestNonFiniteQuery(t *testing.T) {
	traj := mustIntervals(t, &ident, []Interval{{Start: 0, End: 1, AngularVelocity: vec3.Zero}})
	for _, at := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if got := traj.At(at); got != quaternion.Zero {
			t.Fatalf("At(%v) = %v, want zero quaternion", at, got)
		}
		if got := traj.AngularVelocityAt(at); got != vec3.Zero {
			t.Fatalf("AngularVelocityAt(%v) = %v, want zero", at, got)
		}
		if _, ok := traj.IntervalAt(at); ok {
			t.Fatalf("IntervalAt(%v) ok = true, want false", at)
		}
	}
}

// TestZeroValueTrajectory checks that an unbuilt trajectory is empty and safe
// to query.
func TestZeroValueTrajectory(t *testing.T) {
	var traj T
	if traj.Start() != 0 || traj.End() != 0 || traj.Duration() != 0 || traj.NumIntervals() != 0 {
		t.Fatalf("zero trajectory span = [%v, %v) duration %v intervals %d",
			traj.Start(), traj.End(), traj.Duration(), traj.NumIntervals())
	}
	if got := traj.Initial(); got != quaternion.Zero {
		t.Fatalf("Initial of zero trajectory = %v, want zero", got)
	}
	for _, at := range []float64{math.Inf(-1), -1, 0, 1, math.Inf(1)} {
		if got := traj.At(at); got != quaternion.Zero {
			t.Fatalf("At(%v) of zero trajectory = %v, want zero", at, got)
		}
	}
}

// TestIntervalsReturnsCopy checks that the trajectory does not share storage
// with the caller's slice or expose its internal state.
func TestIntervalsReturnsCopy(t *testing.T) {
	intervals := []Interval{{Start: 0, End: 1, AngularVelocity: vec3.T{0, 0, 1}}}
	traj := mustIntervals(t, &ident, intervals)
	intervals[0].AngularVelocity[2] = 99
	got := traj.Intervals()
	if got[0].AngularVelocity[2] != 1 {
		t.Fatalf("Intervals() exposed internal state: %v", got[0])
	}
	grown := traj.Intervals()
	grown[0].AngularVelocity[2] = 42
	if traj.Intervals()[0].AngularVelocity[2] != 1 {
		t.Fatalf("Intervals() shares storage between calls")
	}
}

// TestOrientationIsContinuous samples a multi-interval trajectory densely and
// requires every step to be small and on the same quaternion hemisphere.
func TestOrientationIsContinuous(t *testing.T) {
	traj := mustSamples(t, &ident, []Sample{
		{Time: 0, AngularVelocity: vec3.T{0, 0, 2}},
		{Time: 0.5, AngularVelocity: vec3.T{1, 0, 0}},
		{Time: 1.0, AngularVelocity: vec3.T{0, 1, 0}},
		{Time: 1.5, AngularVelocity: vec3.Zero},
	})
	step := 0.0001
	previous := traj.At(0)
	for at := step; at <= 1.5; at += step {
		got := traj.At(at)
		if dot := quaternion.Dot(&got, &previous); dot < 0 {
			t.Fatalf("sign flip in continuous path at %v (dot %v)", at, dot)
		}
		for i := 0; i < 4; i++ {
			if math.Abs(got[i]-previous[i]) > 0.01 {
				t.Fatalf("discontinuity at %v: %v -> %v", at, previous, got)
			}
		}
		requireUnit(t, got)
		previous = got
	}
}

// BenchmarkAt measures a query on a trajectory with many intervals.
func BenchmarkAt(b *testing.B) {
	initial := quaternion.FromZAxisAngle(0.3)
	intervals := make([]Interval, 100)
	for i := range intervals {
		intervals[i] = Interval{
			Start:           float64(i) * 0.1,
			End:             float64(i+1) * 0.1,
			AngularVelocity: vec3.T{0.1, 0.2, 0.3},
		}
	}
	traj, err := FromIntervals(&initial, intervals)
	if err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		traj.At(float64(i%1000) * 0.01)
	}
}
