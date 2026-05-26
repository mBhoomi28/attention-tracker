import { useState, useRef, useEffect } from "react"
import { FaceLandmarker, FilesetResolver, DrawingUtils } from "@mediapipe/tasks-vision"
import { extractFeatures, classifyEngagement } from "./utils/engagementLogic"
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts"

/**
 * This is the main React component for the attention tracking app. I used jsx for the UI because
 * it works well with React and Vite, but the issue is that mediapipe is mainly for python, and the JS version
 * is not as easy to use. It still works well but the use effects have to do a lot of the work.
 * @returns app
 */
function App() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const landmarkerRef = useRef(null)
  const animFrameRef = useRef(null)
  const closedFramesRef = useRef(0)
  const [status, setStatus] = useState("Starting camera...")
  const [engagement, setEngagement] = useState("Detecting...")
  const [features, setFeatures] = useState({ ear: 0, yaw: 0, pitch: 0 })
  const distractedTimerRef = useRef(0)  // tracks seconds distracted (for the graph and the beeping)
  const drowsyTimerRef = useRef(0)      // tracks seconds drowsy

  const [sessionHistory, setSessionHistory] = useState([])  // array of {time, state}
  const [sessionSeconds, setSessionSeconds] = useState(0)    // how long session has run

  function playBeep(frequency = 440, duration = 0.3) {
  // AudioContext
  const audioCtx = new AudioContext()
  const oscillator = audioCtx.createOscillator()
  const gainNode = audioCtx.createGain()

  oscillator.connect(gainNode)
  gainNode.connect(audioCtx.destination)

  oscillator.frequency.value = frequency  // Hz — 440 is middle A
  oscillator.type = "sine"

  gainNode.gain.setValueAtTime(0.3, audioCtx.currentTime)
  // Fade out smoothly so it doesn't click
  //gainNode.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration)

  oscillator.start(audioCtx.currentTime)
  oscillator.stop(audioCtx.currentTime + duration)
  }

  useEffect(() => {
    async function startCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true })
        const video = videoRef.current
        video.srcObject = stream
        video.onloadedmetadata = () => {
          video.play()
          setStatus("Camera ready. Loading model...")
        }
      } catch (err) {
        setStatus("Camera error: " + err.message)
      }
    }
    startCamera()
  }, [])

  useEffect(() => {
    async function loadModel() {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
      )
      const faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numFaces: 1
      })
      landmarkerRef.current = faceLandmarker
      setStatus("Model loaded. Detecting face...")
    }
    loadModel()
  }, [])

  useEffect(() => {
    // Run every second
    const interval = setInterval(() => {
      if (engagement === "Distracted") {
        distractedTimerRef.current += 1
        //drowsyTimerRef.current = 0  // reset the other

        if (distractedTimerRef.current >= 20 && distractedTimerRef.current % 20 === 0) {
          playBeep(880, 5)  // beep every 30 sec once threshold is hit
        }
      } 
      else if (engagement === "Drowsy") {
        drowsyTimerRef.current += 1
        //distractedTimerRef.current = 0

        if (drowsyTimerRef.current >= 20 && drowsyTimerRef.current % 20 === 0) {
          playBeep(960, 2)  // beep more frequently, higher pitch
        }
      } 
      else {
       // Engaged — reset both
        distractedTimerRef.current = 0
        drowsyTimerRef.current = 0
      }
    }, 1000)

    return () => clearInterval(interval)  // cleanup when component unmounts
  }, [engagement])

  useEffect(() => {
    if (engagement === "Detecting...") return

    const interval = setInterval(() => {
      setSessionSeconds(s => s + 1)
      // Use status to decide whether to log Absent or the current engagement
      const stateToLog = status === "No face detected" ? "Absent" : engagement
      setSessionHistory(prev => [
        ...prev,
        { time: prev.length, state: stateToLog }
      ])
    }, 1000)

    return () => clearInterval(interval)
  }, [engagement, status])  // ← add status as a dependency

  // Separate effect: starts the loop only when BOTH camera and model are ready
  // It watches for status changing to "Model loaded..." as the trigger
  useEffect(() => {
    if (!landmarkerRef.current) return

    const video = videoRef.current
    const canvas = canvasRef.current

    // Guard: don't start if refs aren't attached yet
    if (!video || !canvas) return

    const ctx = canvas.getContext("2d")
    const drawingUtils = new DrawingUtils(ctx)

    function detect() {
      if (video.readyState >= 2) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight

        const results = landmarkerRef.current.detectForVideo(video, performance.now())
        ctx.clearRect(0, 0, canvas.width, canvas.height)

        if (results.faceLandmarks.length > 0) {
          for (const landmarks of results.faceLandmarks) {
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_TESSELATION,
              { color: "#C0C0C070", lineWidth: 1 }
            )
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
              { color: "#30FF30" }
            )
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
              { color: "#30FF30" }
            )
          }

          const lm = results.faceLandmarks[0]
          const feats = extractFeatures(lm)

          if (feats.ear < 0.20) {
            closedFramesRef.current += 1
          } else {
            closedFramesRef.current = 0
          }

          const label = classifyEngagement(feats, closedFramesRef.current)
          setEngagement(label)
          setFeatures(feats)
          setStatus("Face detected")
        } else {
          setStatus("No face detected")
        }
      }

      animFrameRef.current = requestAnimationFrame(detect)
    }

    detect()

    // Cleanup: cancel the loop if the component unmounts
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current)
    }
  }, [status]) // re-runs when status changes — catches the moment model finishes loading

  const stats = {
  Engaged:    0,
  Distracted: 0,
  Drowsy:     0,
  Absent:     0,
}

  sessionHistory.forEach(entry => {
    if(status == "Face detected"){
      stats[entry.state] = (stats[entry.state] || 0) + 1
    }
    else{
      stats[entry.state] = (stats[entry.state] || 0)
    }
  })

  const total = sessionHistory.length || 1  // avoid divide by zero
  const pct = {
    Engaged:    Math.round((stats.Engaged    / total) * 100),
    Distracted: Math.round((stats.Distracted / total) * 100),
    Drowsy:     Math.round((stats.Drowsy     / total) * 100),
    Absent:     Math.round((stats.Absent     / total) * 100),
  }
  // Recharts needs numbers, not strings
  // Encode state as a number for the graph line
  const chartData = sessionHistory.map(entry => ({
    time: entry.time,
    value: entry.state === "Engaged" ? 3 
         : entry.state === "Distracted" ? 2 
         : entry.state === "Drowsy" ? 1 : 0
  }))
  return (
    <div style={{ textAlign: "center", padding: "2rem" }}>
    <h1>Attention Tracker</h1>
    <p>{status}</p>

    {/* Webcam + canvas overlay */}
    <div style={{ position: "relative", display: "inline-block" }}>
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        style={{ width: 640, height: 480 }}
      />
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          width: 640,
          height: 480
        }}
      />
    </div>

    {/* Stats bar */}
    <div style={{ 
      display: "flex", 
      justifyContent: "center", 
      gap: "2rem", 
      marginTop: "1rem",
      fontFamily: "monospace"
    }}>
      <div>
        <div style={{ fontSize: "2rem" }}>{engagement}</div>
        <div style={{ color: "#888" }}>Current state</div>
      </div>
      <div>
        <div style={{ fontSize: "2rem", color: "#4caf50" }}>{pct.Engaged}%</div>
        <div style={{ color: "#888" }}>Engaged</div>
      </div>
      <div>
        <div style={{ fontSize: "2rem", color: "#ff9800" }}>{pct.Distracted}%</div>
        <div style={{ color: "#888" }}>Distracted</div>
      </div>
      <div>
        <div style={{ fontSize: "2rem", color: "#f44336" }}>{pct.Drowsy}%</div>
        <div style={{ color: "#888" }}>Drowsy</div>
      </div>
      <div>
      <div style={{ fontSize: "2rem", color: "#9e9e9e" }}>{pct.Absent}%</div>
        <div style={{ color: "#888" }}>Absent</div>
      </div>
      <div>
        <div style={{ fontSize: "2rem" }}>{sessionSeconds}s</div>
        <div style={{ color: "#888" }}>Session length</div>
      </div>
    </div>

    {/* Engagement graph */}
    <div style={{ marginTop: "2rem", width: "100%", height: 160 }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData}>
          <XAxis 
            dataKey="time" 
            label={{ value: "seconds", position: "insideBottom", offset: -2 }}
            tick={{ fontSize: 11 }}
          />
          <YAxis 
            domain={[0.5, 3.5]}
            ticks={[1, 2, 3]}
            tickFormatter={v => v === 3 ? "Engaged" : v === 2 ? "Distracted" : v === 1 ? "Drowsy" : "Absent"}
            tick={{ fontSize: 11 }}
            width={80}
          />
          <Tooltip 
            formatter={v => v === 3 ? "Engaged" : v === 2 ? "Distracted" : v === 1 ? "Drowsy" : "Absent"}
            labelFormatter={l => `${l}s`}
          />
          <Line 
            type="stepAfter"         
            dataKey="value" 
            dot={false}              
            strokeWidth={2}
            stroke="#378ADD"
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>

    {/* Raw debug numbers */}
    <div style={{ fontFamily: "monospace", color: "#666", marginTop: "0.5rem", fontSize: "0.85rem" }}>
      EAR: {features.ear.toFixed(3)} | Yaw: {features.yaw.toFixed(3)} | Pitch: {features.pitch.toFixed(3)}
    </div>
    </div>
  )
}

export default App