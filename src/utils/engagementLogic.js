// Specific landmark indices from MediaPipe's 468-point face mesh
// These are fixed — always the same points
export const LANDMARKS = {
  // Left eye
  LEFT_EYE_TOP:    159,
  LEFT_EYE_BOTTOM: 145,
  LEFT_EYE_LEFT:   33,
  LEFT_EYE_RIGHT:  133,
  LEFT_EYE_TOP2:   158,
  LEFT_EYE_BOT2:   153,

  // Right eye
  RIGHT_EYE_TOP:    386,
  RIGHT_EYE_BOTTOM: 374,
  RIGHT_EYE_LEFT:   362,
  RIGHT_EYE_RIGHT:  263,
  RIGHT_EYE_TOP2:   385,
  RIGHT_EYE_BOT2:   380,

  // Head pose reference points
  NOSE_TIP:       1,
  CHIN:           152,
  LEFT_EAR:       234,
  RIGHT_EAR:      454,
  FOREHEAD:       10,
}

// Euclidean distance between two landmarks
function dist(a, b) {
  return Math.sqrt(
    Math.pow(a.x - b.x, 2) +
    Math.pow(a.y - b.y, 2)
  )
}

// EAR for one eye using 6 landmark points
function eyeAspectRatio(top, bottom, left, right, top2, bot2) {
  const A = dist(top, bottom)
  const B = dist(top2, bot2)
  const C = dist(left, right)
  return (A + B) / (2.0 * C)
}

export function extractFeatures(landmarks) {
  const L = LANDMARKS

  // --- EAR (average of both eyes) ---
  const leftEAR = eyeAspectRatio(
    landmarks[L.LEFT_EYE_TOP],
    landmarks[L.LEFT_EYE_BOTTOM],
    landmarks[L.LEFT_EYE_LEFT],
    landmarks[L.LEFT_EYE_RIGHT],
    landmarks[L.LEFT_EYE_TOP2],
    landmarks[L.LEFT_EYE_BOT2]
  )
  const rightEAR = eyeAspectRatio(
    landmarks[L.RIGHT_EYE_TOP],
    landmarks[L.RIGHT_EYE_BOTTOM],
    landmarks[L.RIGHT_EYE_LEFT],
    landmarks[L.RIGHT_EYE_RIGHT],
    landmarks[L.RIGHT_EYE_TOP2],
    landmarks[L.RIGHT_EYE_BOT2]
  )
  const ear = (leftEAR + rightEAR) / 2

  // --- Head Yaw (left/right turn) ---
  // Nose x relative to the midpoint between ears
  // Normalized coords: 0 = left edge, 1 = right edge of frame
  const earMidX = (landmarks[L.LEFT_EAR].x + landmarks[L.RIGHT_EAR].x) / 2
  const noseX   = landmarks[L.NOSE_TIP].x
  // Positive = nose right of center = head turned left
  const yaw = noseX - earMidX

  // --- Head Pitch (up/down tilt) ---
  const faceMidY = (landmarks[L.FOREHEAD].y + landmarks[L.CHIN].y) / 2
  const noseY    = landmarks[L.NOSE_TIP].y
  // Positive = nose below center = head tilted down
  const pitch = noseY - faceMidY

  return { ear, yaw, pitch }
}

// Thresholds — you'll tune these later
const EAR_THRESHOLD   = 0.20   // below this = eyes closed
const YAW_THRESHOLD   = 0.06   // beyond this = head turned away
const PITCH_THRESHOLD = 0.06   // beyond this = head tilted

export function classifyEngagement(features, closedFrameCount) {
  const { ear, yaw, pitch } = features

  const eyesClosed  = ear < EAR_THRESHOLD
  const headTurned  = Math.abs(yaw) > YAW_THRESHOLD
  // Only count downward pitch as distracted, not upward
  // Looking down = positive pitch value in our coordinate system
  const lookingDown = pitch > PITCH_THRESHOLD
  const headTilted  = Math.abs(pitch) > PITCH_THRESHOLD

  // Distracted takes priority — head is clearly moving somewhere
  // Looking down at a phone is distraction, not drowsiness
  if (headTurned || lookingDown) {
    return "Distracted"
  }

  // Only classify as drowsy if head is relatively still
  // This way "looking down" can't trigger drowsy anymore
  if (closedFrameCount > 15 && !headTilted) {
    return "Drowsy"
  }

  // Eyes closing BUT head is moving = distracted (not drowsy)
  if (closedFrameCount > 15 && headTilted) {
    return "Distracted"
  }

  return "Engaged"
}