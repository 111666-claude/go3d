// Package attitude contains a float64 piecewise constant angular velocity attitude trajectory type T.
//
// A trajectory is built from an initial orientation and time-ordered local
// angular velocity intervals. Within an interval the angular velocity is
// constant and expressed in the local (body) frame of the moving object. The
// orientation at time t is
//
//	q(t) = q(start) * FromAxisAngle(unit(omega), |omega|*(t-start))
//
// where * is quaternion multiplication. Local angular velocities are composed
// by right multiplication in time order, so rotating around the local X axis
// and then around the (rotated) local Z axis gives a different attitude than
// rotating around Z first and then around X. The three components of omega
// describe one rotation axis in the right-handed X x Y = Z coordinate system;
// they are not three independent Euler angle rates that would be added.
//
// Adjacent intervals share their boundary attitude: the attitude at the end of
// one interval is the attitude at the start of the next one. Gaps between
// intervals hold the last attitude, which behaves like a gap with zero angular
// velocity.
//
// The initial quaternion is normalized, so non-unit input is accepted. Its sign
// is canonicalized: the scalar part is non-negative, and if the scalar part is
// exactly zero the largest-magnitude vector component is non-negative. q and -q
// describe the same attitude and therefore build exactly the same trajectory.
// A zero, non-finite or otherwise unusable initial quaternion is rejected with
// an error.
//
// Every orientation returned by At is a unit quaternion. Queries are clamped to
// the trajectory's time span, so times before Start() return the initial
// attitude and times at or after End() return the final attitude. Queries
// inside a gap return the attitude held there. A non-finite query time returns
// quaternion.Zero, as does a query on the zero value of T, which is an empty
// trajectory.
//
// This package is the float64 counterpart of github.com/ungerik/go3d/attitude
// and follows the same semantics exactly.
package attitude

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/ungerik/go3d/float64/quaternion"
	"github.com/ungerik/go3d/float64/vec3"
)

// Errors returned by FromIntervals and FromSamples for invalid input.
var (
	// ErrNoIntervals is returned when a trajectory is built without intervals.
	ErrNoIntervals = errors.New("attitude: at least one interval is required")

	// ErrNoSamples is returned when a trajectory is built from fewer than two samples.
	ErrNoSamples = errors.New("attitude: at least two samples are required")

	// ErrNonFinite is returned when a time, angular velocity, quaternion
	// component, duration or rotation angle is not finite.
	ErrNonFinite = errors.New("attitude: values must be finite")

	// ErrIntervalRange is returned when an interval does not satisfy Start < End.
	ErrIntervalRange = errors.New("attitude: interval Start must be less than End")

	// ErrTimeOrder is returned when intervals overlap or are not ordered by
	// increasing time, and when sample times are not strictly increasing.
	ErrTimeOrder = errors.New("attitude: times must be strictly increasing and intervals must not overlap")

	// ErrZeroQuaternion is returned when the initial quaternion has zero norm
	// and can not be normalized.
	ErrZeroQuaternion = errors.New("attitude: initial quaternion must have a non-zero norm")
)

// Interval describes a constant local angular velocity over the half-open time
// interval [Start, End).
//
// AngularVelocity is expressed in the local (body) frame of the moving object.
// Its direction is the rotation axis and its length the angular speed in
// radians per unit time. A zero AngularVelocity keeps the attitude unchanged
// for the duration of the interval.
type Interval struct {
	Start float64
	End   float64

	// AngularVelocity is the constant local angular velocity in radians per
	// second. Its direction is the rotation axis, its length the angular speed.
	AngularVelocity vec3.T
}

// Sample is a local angular velocity measured at Time.
//
// Samples are used by FromSamples, where the angular velocity of sample i
// applies from samples[i].Time until samples[i+1].Time.
type Sample struct {
	Time            float64
	AngularVelocity vec3.T
}

// T is an immutable piecewise constant angular velocity attitude trajectory.
//
// It is safe for concurrent reads. Build one with FromIntervals or FromSamples.
// The zero value of T is an empty trajectory: Start, End and Duration are zero,
// Initial returns quaternion.Zero and At returns quaternion.Zero for every time.
type T struct {
	start     float64
	end       float64
	intervals []Interval
	// boundaries[i] is the attitude at intervals[i].Start. The last entry is
	// the attitude at the end of the last interval.
	boundaries []quaternion.T
}

// FromIntervals builds a trajectory from an initial orientation and time
// ordered local angular velocity intervals.
//
// The initial quaternion is normalized and its sign canonicalized, so it does
// not have to be unit length and q and -q build the same trajectory. Inputs are
// copied; later changes to intervals do not affect the trajectory.
//
// Every interval must have finite Start, End and AngularVelocity, must satisfy
// Start < End, and intervals must not overlap. Gaps between intervals are
// allowed and hold the previous attitude. Duplicate or reversed interval times,
// non-finite values and zero or non-finite initial quaternions are reported as
// errors.
//
// The returned trajectory is safe for concurrent reads.
func FromIntervals(initial *quaternion.T, intervals []Interval) (T, error) {
	init, err := normalizeInitial(initial)
	if err != nil {
		return T{}, err
	}
	if len(intervals) == 0 {
		return T{}, ErrNoIntervals
	}

	ivs := make([]Interval, len(intervals))
	copy(ivs, intervals)

	var previousEnd float64
	for i := range ivs {
		iv := &ivs[i]
		if !finite64(iv.Start) || !finite64(iv.End) || !finiteVec3(&iv.AngularVelocity) {
			return T{}, fmt.Errorf("%w: interval %d", ErrNonFinite, i)
		}
		if !(iv.Start < iv.End) {
			return T{}, fmt.Errorf("%w: interval %d", ErrIntervalRange, i)
		}
		duration := iv.End - iv.Start
		angle := iv.AngularVelocity.Length() * duration
		if !finite64(duration) || !finite64(angle) {
			return T{}, fmt.Errorf("%w: interval %d duration or rotation angle", ErrNonFinite, i)
		}
		if i > 0 && iv.Start < previousEnd {
			return T{}, fmt.Errorf("%w: interval %d starts before interval %d ends", ErrTimeOrder, i, i-1)
		}
		previousEnd = iv.End
	}

	traj := T{
		start:     ivs[0].Start,
		end:       ivs[len(ivs)-1].End,
		intervals: ivs,
	}
	traj.boundaries = make([]quaternion.T, len(ivs)+1)
	traj.boundaries[0] = init
	for i := range ivs {
		traj.boundaries[i+1] = mulDelta(&traj.boundaries[i], &ivs[i].AngularVelocity, ivs[i].End-ivs[i].Start)
	}
	return traj, nil
}

// FromSamples builds a trajectory from an initial orientation and time ordered
// angular velocity samples.
//
// The angular velocity of sample i applies from samples[i].Time until
// samples[i+1].Time. The last sample only marks the end of the trajectory; its
// angular velocity has no following interval and is not used for the attitude.
// At least two samples are required.
//
// Times must be finite and strictly increasing. Sample angular velocities must
// be finite, including the last one. See FromIntervals for the handling of the
// initial quaternion, zero angular velocities and gaps (a zero-length interval
// is not allowed, use a gap for a pause).
func FromSamples(initial *quaternion.T, samples []Sample) (T, error) {
	if len(samples) < 2 {
		return T{}, ErrNoSamples
	}
	for i := range samples {
		if !finite64(samples[i].Time) || !finiteVec3(&samples[i].AngularVelocity) {
			return T{}, fmt.Errorf("%w: sample %d", ErrNonFinite, i)
		}
		if i > 0 && !(samples[i-1].Time < samples[i].Time) {
			return T{}, fmt.Errorf("%w: sample %d time", ErrTimeOrder, i)
		}
	}

	intervals := make([]Interval, len(samples)-1)
	for i := range intervals {
		intervals[i] = Interval{
			Start:           samples[i].Time,
			End:             samples[i+1].Time,
			AngularVelocity: samples[i].AngularVelocity,
		}
	}
	return FromIntervals(initial, intervals)
}

// Start returns the time of the start of the first interval.
// It is zero for the zero value of T.
func (traj *T) Start() float64 {
	return traj.start
}

// End returns the time of the end of the last interval.
// It is zero for the zero value of T.
func (traj *T) End() float64 {
	return traj.end
}

// Duration returns End() - Start(), the time span covered by the intervals.
func (traj *T) Duration() float64 {
	return traj.end - traj.start
}

// NumIntervals returns the number of angular velocity intervals.
func (traj *T) NumIntervals() int {
	return len(traj.intervals)
}

// Initial returns the unit orientation at Start().
//
// It is the normalized, sign-canonicalized version of the quaternion passed to
// FromIntervals. It is quaternion.Zero for the zero value of T.
func (traj *T) Initial() quaternion.T {
	if len(traj.boundaries) == 0 {
		return quaternion.Zero
	}
	return traj.boundaries[0]
}

// Intervals returns a copy of the trajectory's intervals.
func (traj *T) Intervals() []Interval {
	return append([]Interval(nil), traj.intervals...)
}

// At returns the unit orientation at time t.
//
// Times before Start() are clamped to the initial attitude, times at or after
// End() are clamped to the final attitude. Inside a gap between intervals, At
// returns the attitude held after the previous interval. A non-finite t, or any
// t for the zero value of T, returns quaternion.Zero.
//
// The orientation is continuous across interval boundaries. Both q and -q
// describe the same attitude; the returned sign follows the continuous path
// that starts at Initial() and rotations larger than a full turn are not
// wrapped, so a path of 4 pi radians ends at the negated quaternion that
// represents the same attitude as the start.
func (traj *T) At(t float64) quaternion.T {
	if !finite64(t) || len(traj.intervals) == 0 {
		return quaternion.Zero
	}
	if t < traj.start {
		return traj.boundaries[0]
	}
	if t >= traj.end {
		return traj.boundaries[len(traj.intervals)]
	}

	i := sort.Search(len(traj.intervals), func(i int) bool {
		return traj.intervals[i].Start > t
	}) - 1
	if i < 0 {
		return traj.boundaries[0]
	}
	return traj.orientationInInterval(i, t)
}

// AngularVelocityAt returns the local angular velocity in effect at time t.
//
// At an interval boundary the angular velocity of the interval that starts
// there is returned. In a gap between intervals, before Start() or at/after
// End(), AngularVelocityAt returns vec3.Zero. A non-finite t and the zero value
// of T also return vec3.Zero.
func (traj *T) AngularVelocityAt(t float64) vec3.T {
	iv, ok := traj.IntervalAt(t)
	if !ok {
		return vec3.Zero
	}
	return iv.AngularVelocity
}

// IntervalAt returns the interval that covers t and whether t lies in an
// interval.
//
// Intervals are half-open [Start, End). At an interval boundary the interval
// that starts there is returned. For times in a gap, before Start() or at/after
// End(), ok is false and the zero Interval is returned.
func (traj *T) IntervalAt(t float64) (iv Interval, ok bool) {
	if !finite64(t) || t < traj.start || t >= traj.end {
		return Interval{}, false
	}
	i := sort.Search(len(traj.intervals), func(i int) bool {
		return traj.intervals[i].Start > t
	}) - 1
	if i < 0 {
		return Interval{}, false
	}
	iv = traj.intervals[i]
	if t >= iv.End {
		return Interval{}, false
	}
	return iv, true
}

// orientationInInterval returns the orientation at t, which must lie in
// interval i or in the gap after it.
func (traj *T) orientationInInterval(i int, t float64) quaternion.T {
	iv := &traj.intervals[i]
	if t >= iv.End {
		return traj.boundaries[i+1]
	}
	return mulDelta(&traj.boundaries[i], &iv.AngularVelocity, t-iv.Start)
}

// mulDelta multiplies base by the rotation described by omega over dt.
// It is the only place where orientations are advanced, so interval boundary
// orientations and partial interval queries use exactly the same arithmetic.
func mulDelta(base *quaternion.T, omega *vec3.T, dt float64) quaternion.T {
	delta := deltaRotation(omega, dt)
	if delta == quaternion.Ident {
		return *base
	}
	return quaternion.Mul(base, &delta)
}

// deltaRotation returns the local rotation for a constant angular velocity
// omega over dt. Zero angular velocity or zero duration yields Ident.
func deltaRotation(omega *vec3.T, dt float64) quaternion.T {
	if dt == 0 {
		return quaternion.Ident
	}
	speed := omega.Length()
	if speed == 0 {
		return quaternion.Ident
	}
	angle := speed * dt
	if angle == 0 {
		return quaternion.Ident
	}
	axis := vec3.T{omega[0] / speed, omega[1] / speed, omega[2] / speed}
	return quaternion.FromAxisAngle(&axis, angle)
}

// normalizeInitial validates, normalizes and canonicalizes the initial
// quaternion.
func normalizeInitial(q *quaternion.T) (quaternion.T, error) {
	for i := 0; i < 4; i++ {
		if !finite64(q[i]) {
			return quaternion.T{}, fmt.Errorf("%w: initial quaternion component %d", ErrNonFinite, i)
		}
	}

	// Scale by the largest component before squaring, so both very small and
	// very large finite quaternions normalize without overflow or underflow.
	largest := math.Abs(q[0])
	for i := 1; i < 4; i++ {
		if a := math.Abs(q[i]); a > largest {
			largest = a
		}
	}
	if largest == 0 {
		return quaternion.T{}, ErrZeroQuaternion
	}
	scaled := quaternion.T{
		q[0] / largest,
		q[1] / largest,
		q[2] / largest,
		q[3] / largest,
	}
	norm := math.Sqrt(scaled.Norm())
	if norm == 0 || !finite64(norm) {
		return quaternion.T{}, ErrZeroQuaternion
	}
	result := quaternion.T{
		scaled[0] / norm,
		scaled[1] / norm,
		scaled[2] / norm,
		scaled[3] / norm,
	}
	return canonicalInitial(result), nil
}

// canonicalInitial makes q and -q produce the same unit quaternion. The scalar
// part is made non-negative; if it is exactly zero, the vector part is made
// non-negative at its largest-magnitude component. Negative zero components are
// turned into positive zero so equal attitudes compare and print identically.
func canonicalInitial(q quaternion.T) quaternion.T {
	if q[3] < 0 {
		q = quaternion.T{-q[0], -q[1], -q[2], -q[3]}
	} else if q[3] == 0 {
		largest := math.Abs(q[0])
		index := 0
		for i := 1; i < 3; i++ {
			if a := math.Abs(q[i]); a > largest {
				largest = a
				index = i
			}
		}
		if q[index] < 0 {
			q = quaternion.T{-q[0], -q[1], -q[2], -q[3]}
		}
	}
	for i := 0; i < 4; i++ {
		if q[i] == 0 {
			q[i] = 0
		}
	}
	return q
}

func finite64(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

func finiteVec3(v *vec3.T) bool {
	return finite64(v[0]) && finite64(v[1]) && finite64(v[2])
}
