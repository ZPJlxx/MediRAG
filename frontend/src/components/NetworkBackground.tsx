import { useEffect, useRef } from 'react'

interface Particle {
  x: number
  y: number
  vx: number
  vy: number
  radius: number
  phase: number
  capturedFor: number
}

/** "r, g, b" 形式的通道值，绘制时拼进 rgba() 并按场景叠加透明度 */
interface NetworkColors {
  particle: string
  link: string
  pointer: string
}

interface NetworkOptions {
  /** 每 density 平方像素一个粒子，结果夹到 [minParticles, maxParticles] */
  density: number
  maxParticles: number
  minParticles: number
  speed: number
  /** 粒子间距小于该值时画连线 */
  linkDistance: number
  pointerRadius: number
  pointerForce: number
  /** 粒子半径区间 */
  particleRadius: [number, number]
  lineWidth: number
  colors: NetworkColors
}

// 默认按「深色渐变背景 + 浅色粒子」配色（登录页）
const DEFAULT_OPTIONS: NetworkOptions = {
  density: 5600,
  maxParticles: 300,
  minParticles: 110,
  speed: 24,
  linkDistance: 165,
  pointerRadius: 320,
  pointerForce: 320,
  particleRadius: [1.2, 2.8],
  lineWidth: 0.8,
  colors: { particle: '255, 255, 255', link: '255, 255, 255', pointer: '255, 255, 255' },
}

// 光标静止超过该时长后停止吸引：输入账号密码时背景恢复平静
const POINTER_IDLE_MS = 2200

/**
 * 粒子网络：节点自由漂移、近邻之间连线；光标附近的节点被吸向光标，
 * 到达后从页面边缘重新进入，形成持续的内向流动。纯 Canvas 实现，无第三方依赖。
 */
class ParticleNetwork {
  private readonly canvas: HTMLCanvasElement
  private readonly ctx: CanvasRenderingContext2D
  private readonly options: NetworkOptions
  private readonly particles: Particle[] = []
  private readonly pointer = { x: -9999, y: -9999, active: false }
  private readonly reducedMotion = matchMedia('(prefers-reduced-motion: reduce)')
  private readonly resizeObserver = new ResizeObserver(() => this.resize())
  private width = 0
  private height = 0
  private frame = 0
  private lastTime = 0
  private running = false
  private idleTimer: ReturnType<typeof setTimeout> | null = null

  constructor(canvas: HTMLCanvasElement, options: Partial<NetworkOptions> = {}) {
    const ctx = canvas.getContext('2d', { alpha: true })
    if (!ctx) {
      throw new Error('当前环境不支持 Canvas 2D')
    }
    this.canvas = canvas
    this.ctx = ctx
    this.options = {
      ...DEFAULT_OPTIONS,
      ...options,
      colors: { ...DEFAULT_OPTIONS.colors, ...options.colors },
    }

    window.addEventListener('pointermove', this.onPointerMove, { passive: true })
    document.addEventListener('visibilitychange', this.onVisibility)
    this.resizeObserver.observe(canvas)
    this.resize()
  }

  // ---------- 粒子 ----------

  private randomParticle(): Particle {
    const [minRadius, maxRadius] = this.options.particleRadius
    const angle = Math.random() * Math.PI * 2
    const speed = this.options.speed * (0.45 + Math.random() * 0.75)
    return {
      x: Math.random() * this.width,
      y: Math.random() * this.height,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed,
      radius: minRadius + Math.random() * (maxRadius - minRadius),
      phase: Math.random() * Math.PI * 2,
      capturedFor: 0,
    }
  }

  /** 把粒子放到随机一条页面边缘之外，朝页面内飞 */
  private placeAtRandomEdge(particle: Particle) {
    const edge = Math.floor(Math.random() * 4)
    const margin = 8
    const speed = this.options.speed * (0.75 + Math.random() * 0.9)
    const spread = (Math.random() - 0.5) * speed * 0.7

    if (edge === 0) {
      particle.x = Math.random() * this.width; particle.y = -margin
      particle.vx = spread; particle.vy = speed
    } else if (edge === 1) {
      particle.x = this.width + margin; particle.y = Math.random() * this.height
      particle.vx = -speed; particle.vy = spread
    } else if (edge === 2) {
      particle.x = Math.random() * this.width; particle.y = this.height + margin
      particle.vx = spread; particle.vy = -speed
    } else {
      particle.x = -margin; particle.y = Math.random() * this.height
      particle.vx = speed; particle.vy = spread
    }
    particle.capturedFor = 0
  }

  private syncParticleCount() {
    const count = Math.round((this.width * this.height) / this.options.density)
    const desired = Math.max(this.options.minParticles, Math.min(this.options.maxParticles, count))
    while (this.particles.length < desired) this.particles.push(this.randomParticle())
    if (this.particles.length > desired) this.particles.length = desired
  }

  // ---------- 尺寸与交互 ----------

  private resize() {
    const rect = this.canvas.getBoundingClientRect()
    this.width = Math.max(1, rect.width || window.innerWidth)
    this.height = Math.max(1, rect.height || window.innerHeight)
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    this.canvas.width = Math.round(this.width * dpr)
    this.canvas.height = Math.round(this.height * dpr)
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    this.syncParticleCount()
    // 动画循环没在跑时（减少动效 / 后台标签页）主动补画一帧，否则缩放窗口后画布是空白
    if (!this.running) this.draw(0)
  }

  private onPointerMove = (event: PointerEvent) => {
    const rect = this.canvas.getBoundingClientRect()
    this.pointer.x = event.clientX - rect.left
    this.pointer.y = event.clientY - rect.top
    this.pointer.active = true
    if (this.idleTimer) clearTimeout(this.idleTimer)
    this.idleTimer = setTimeout(this.releasePointer, POINTER_IDLE_MS)
  }

  private releasePointer = () => {
    this.pointer.active = false
    this.pointer.x = this.pointer.y = -9999
  }

  private onVisibility = () => {
    if (document.hidden) this.stop()
    else this.start()
  }

  // ---------- 动画 ----------

  private update(dt: number) {
    const { pointerRadius, pointerForce, speed } = this.options
    const pointerActive = this.pointer.active

    for (const p of this.particles) {
      if (pointerActive) {
        const dx = this.pointer.x - p.x
        const dy = this.pointer.y - p.y
        const distance = Math.hypot(dx, dy) || 1
        if (distance < pointerRadius) {
          const falloff = 1 - distance / pointerRadius
          const responseRate = (pointerForce / 28) * (0.22 + 0.78 * falloff)
          const follow = 1 - Math.exp(-responseRate * dt)
          p.x += dx * follow
          p.y += dy * follow
          p.vx *= 0.72
          p.vy *= 0.72
          p.capturedFor += dt

          // 到达光标附近或被吸引过久：从页面边缘重新进入，避免堆成一团
          if (distance < 16 || p.capturedFor > 2.8) {
            this.placeAtRandomEdge(p)
            continue
          }
        } else {
          p.capturedFor = 0
        }
      } else {
        p.capturedFor = 0
      }

      const maxSpeed = speed * (pointerActive ? 5.5 : 2.5)
      const velocity = Math.hypot(p.vx, p.vy)
      if (velocity > maxSpeed) {
        p.vx = (p.vx / velocity) * maxSpeed
        p.vy = (p.vy / velocity) * maxSpeed
      }

      // 很轻的阻尼，让刚从边缘进入的粒子保持漂移
      const drag = Math.pow(0.995, dt * 60)
      p.vx *= drag
      p.vy *= drag
      p.x += p.vx * dt
      p.y += p.vy * dt
      p.phase += dt * 1.8

      const margin = 12
      if (p.x < -margin) p.x = this.width + margin
      if (p.x > this.width + margin) p.x = -margin
      if (p.y < -margin) p.y = this.height + margin
      if (p.y > this.height + margin) p.y = -margin
    }
  }

  private draw(time: number) {
    const ctx = this.ctx
    const { linkDistance, lineWidth, colors, pointerRadius } = this.options
    const { pointer, particles } = this
    ctx.clearRect(0, 0, this.width, this.height)

    if (pointer.active) {
      const glow = ctx.createRadialGradient(
        pointer.x, pointer.y, 0, pointer.x, pointer.y, pointerRadius * 1.55,
      )
      glow.addColorStop(0, `rgba(${colors.pointer}, 0.14)`)
      glow.addColorStop(0.3, `rgba(${colors.pointer}, 0.05)`)
      glow.addColorStop(0.65, `rgba(${colors.pointer}, 0.02)`)
      glow.addColorStop(1, `rgba(${colors.pointer}, 0)`)
      ctx.fillStyle = glow
      ctx.fillRect(0, 0, this.width, this.height)

      // 光标与附近粒子直接连线，移动时立刻有反馈
      for (const p of particles) {
        const distance = Math.hypot(p.x - pointer.x, p.y - pointer.y)
        if (distance >= pointerRadius) continue
        const alpha = Math.pow(1 - distance / pointerRadius, 1.5) * 0.4
        ctx.strokeStyle = `rgba(${colors.pointer}, ${alpha})`
        ctx.lineWidth = 0.9
        ctx.beginPath()
        ctx.moveTo(pointer.x, pointer.y)
        ctx.lineTo(p.x, p.y)
        ctx.stroke()
      }
    }

    ctx.lineWidth = lineWidth
    for (let i = 0; i < particles.length; i++) {
      const a = particles[i]
      for (let j = i + 1; j < particles.length; j++) {
        const b = particles[j]
        const distance = Math.hypot(a.x - b.x, a.y - b.y)
        if (distance >= linkDistance) continue
        const pointerBoost = pointer.active &&
          Math.min(Math.hypot(a.x - pointer.x, a.y - pointer.y), Math.hypot(b.x - pointer.x, b.y - pointer.y)) < pointerRadius
          ? 2.4 : 1
        ctx.strokeStyle = `rgba(${colors.link}, ${(1 - distance / linkDistance) * 0.26 * pointerBoost})`
        ctx.beginPath()
        ctx.moveTo(a.x, a.y)
        ctx.lineTo(b.x, b.y)
        ctx.stroke()
      }
    }

    for (const p of particles) {
      const pointerDistance = pointer.active
        ? Math.hypot(p.x - pointer.x, p.y - pointer.y)
        : Infinity
      const nearPointer = pointerDistance < pointerRadius
      const pulse = 1 + Math.sin(time * 0.0015 + p.phase) * 0.08
      ctx.fillStyle = nearPointer
        ? `rgba(${colors.particle}, 0.85)`
        : `rgba(${colors.particle}, 0.6)`
      ctx.beginPath()
      ctx.arc(p.x, p.y, p.radius * pulse * (nearPointer ? 1.3 : 1), 0, Math.PI * 2)
      ctx.fill()
    }
  }

  private tick = (time: number) => {
    if (!this.running) return
    // 运行途中系统切到「减少动效」：停下循环，只留一帧静态网络
    if (this.reducedMotion.matches) {
      this.running = false
      this.draw(0)
      return
    }
    const dt = Math.min((time - this.lastTime) / 1000 || 0, 0.033)
    this.lastTime = time
    this.update(dt)
    this.draw(time)
    this.frame = requestAnimationFrame(this.tick)
  }

  start() {
    if (this.running) return
    // 系统开启「减少动效」：只画一帧静态网络，不启动动画循环
    if (this.reducedMotion.matches) {
      this.draw(0)
      return
    }
    this.running = true
    this.lastTime = performance.now()
    this.frame = requestAnimationFrame(this.tick)
  }

  private stop() {
    this.running = false
    cancelAnimationFrame(this.frame)
  }

  destroy() {
    this.stop()
    if (this.idleTimer) clearTimeout(this.idleTimer)
    this.resizeObserver.disconnect()
    window.removeEventListener('pointermove', this.onPointerMove)
    document.removeEventListener('visibilitychange', this.onVisibility)
  }
}

interface NetworkBackgroundProps {
  className?: string
  options?: Partial<NetworkOptions>
}

export default function NetworkBackground({ className, options }: NetworkBackgroundProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  // 网络只在挂载时创建一次；options 经 ref 读取，调用方传字面量也不会在每次渲染时重建画布
  const optionsRef = useRef(options)
  optionsRef.current = options

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const network = new ParticleNetwork(canvas, optionsRef.current)
    network.start()
    return () => network.destroy()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return <canvas ref={canvasRef} className={className} aria-hidden="true" />
}
