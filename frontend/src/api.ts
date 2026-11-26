import type {
  ClarifyAnswerItem,
  KnowledgeListResponse,
  KnowledgeSearchResponse,
  LoginResponse,
  PatientChatHistoryResponse,
  PatientChatResponse,
  PatientChatSessionsResponse,
  StartWorkflowRequest,
  StartWorkflowResponse,
  SubmitClarificationResponse,
  SubmitLabResultsResponse,
  SuccessResponse,
  UploadKnowledgeResponse,
  UserCreateRequest,
  UserInfo,
  UserListItem,
  UserUpdateRequest,
  WorkflowHistoryResponse,
  WorkflowStatusResponse,
  LabResultItem,
} from './types'

const BASE = import.meta.env.VITE_API_BASE_URL || ''

function authHeaders(): HeadersInit {
  const token = localStorage.getItem('medirag_token')
  return token ? { Authorization: `Bearer ${token}` } : {}
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

function extractDetail(data: unknown, status: number): string {
  if (!data || !isRecord(data)) return `请求失败 (${status})`
  // 统一错误体 {code, message, request_id}：优先展示 message，报障时附上 request_id
  if (typeof data.message === 'string' && data.message) {
    // 参数校验失败时 message 只是笼统文案，具体哪个字段不合规写在 detail 里
    const detailText = typeof data.detail === 'string' && data.detail !== data.message
      ? `：${data.detail}`
      : ''
    const traceId = typeof data.request_id === 'string' && data.request_id
      ? `（追踪号 ${data.request_id}）`
      : ''
    return `${data.message}${detailText}${traceId}`
  }
  const detail = data.detail
  if (typeof detail === 'string') return detail
  // FastAPI/Pydantic 校验错误是数组：[{loc, msg, type}, ...]
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        if (!isRecord(d)) return '无效'
        const loc = d.loc
        const field = Array.isArray(loc) ? loc.join('.') : loc
        const message = d.msg || d.type || '无效'
        return `${field || ''}: ${message}`.replace(/^: /, '')
      })
      .join('; ')
  }
  if (isRecord(detail)) {
    const message = detail.message || detail.msg
    return typeof message === 'string' ? message : JSON.stringify(detail)
  }
  return `请求失败 (${status})`
}

async function handle<T>(response: Response, { authRedirect = true } = {}): Promise<T> {
  if (response.status === 401 && authRedirect) {
    localStorage.removeItem('medirag_token')
    localStorage.removeItem('medirag_user')
    window.location.reload()
    throw new Error('登录已过期，请重新登录')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(extractDetail(data, response.status))
  }
  return data as T
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error || '未知错误')
}

export async function apiLogin(username: string, password: string): Promise<UserInfo> {
  const response = await fetch(`${BASE}/api/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  // 登录本身的 401 是凭据错误，需展示后端文案，不能触发"会话过期"整页刷新
  const data = await handle<LoginResponse>(response, { authRedirect: false })
  localStorage.setItem('medirag_token', data.token)
  localStorage.setItem('medirag_user', JSON.stringify(data.user))
  return data.user
}

export function apiLogout(): void {
  localStorage.removeItem('medirag_token')
  localStorage.removeItem('medirag_user')
  window.location.reload()
}

export function currentUser(): UserInfo | null {
  try {
    const raw = localStorage.getItem('medirag_user')
    if (!raw) return null
    const parsed = JSON.parse(raw) as unknown
    if (
      !isRecord(parsed)
      || typeof parsed.id !== 'number'
      || typeof parsed.username !== 'string'
      || typeof parsed.nickname !== 'string'
      || (parsed.role !== 'admin' && parsed.role !== 'doctor')
    ) {
      return null
    }
    return {
      id: parsed.id,
      username: parsed.username,
      nickname: parsed.nickname,
      role: parsed.role,
    }
  } catch {
    return null
  }
}

// ---- 用户管理（admin）----
export const apiListUsers = (): Promise<UserListItem[]> =>
  fetch(`${BASE}/api/users`, { headers: authHeaders() }).then((response) => handle<UserListItem[]>(response))

export const apiCreateUser = (body: UserCreateRequest): Promise<{ success: true; id: number }> =>
  fetch(`${BASE}/api/users`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify(body),
  }).then((response) => handle<{ success: true; id: number }>(response))

export const apiUpdateUser = (id: number, body: UserUpdateRequest): Promise<SuccessResponse> =>
  fetch(`${BASE}/api/users/${id}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify(body),
  }).then((response) => handle<SuccessResponse>(response))

export const apiDeleteUser = (id: number): Promise<SuccessResponse> =>
  fetch(`${BASE}/api/users/${id}`, { method: 'DELETE', headers: authHeaders() }).then((response) => handle<SuccessResponse>(response))

// ---- 知识库 ----
export const apiListKnowledge = (): Promise<KnowledgeListResponse> =>
  fetch(`${BASE}/api/knowledge/files`, { headers: authHeaders() }).then((response) => handle<KnowledgeListResponse>(response))

export async function apiUploadKnowledge(file: File): Promise<UploadKnowledgeResponse> {
  const form = new FormData()
  form.append('file', file)
  return handle<UploadKnowledgeResponse>(await fetch(`${BASE}/api/knowledge/upload`, {
    method: 'POST',
    headers: authHeaders(),
    body: form,
  }))
}

export const apiDeleteKnowledge = (filename: string): Promise<SuccessResponse> =>
  fetch(`${BASE}/api/knowledge/files/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
    headers: authHeaders(),
  }).then((response) => handle<SuccessResponse>(response))

export const apiSearchKnowledge = (query: string, topK = 5): Promise<KnowledgeSearchResponse> =>
  fetch(`${BASE}/api/knowledge/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify({ query, top_k: topK }),
  }).then((response) => handle<KnowledgeSearchResponse>(response))

// ---- 诊疗工作流 ----
export const apiStartWorkflow = (body: StartWorkflowRequest): Promise<StartWorkflowResponse> =>
  fetch(`${BASE}/api/workflow/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify(body),
  }).then((response) => handle<StartWorkflowResponse>(response))

export const apiWorkflowStatus = (id: number): Promise<WorkflowStatusResponse> =>
  fetch(`${BASE}/api/workflow/${id}/status`, { headers: authHeaders() }).then((response) => handle<WorkflowStatusResponse>(response))

export const apiSubmitLabResults = (id: number, labResults: LabResultItem[]): Promise<SubmitLabResultsResponse> =>
  fetch(`${BASE}/api/workflow/${id}/lab-results`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify({ lab_results: labResults }),
  }).then((response) => handle<SubmitLabResultsResponse>(response))

export const apiSubmitClarification = (id: number, answers: ClarifyAnswerItem[]): Promise<SubmitClarificationResponse> =>
  fetch(`${BASE}/api/workflow/${id}/clarify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify({ answers }),
  }).then((response) => handle<SubmitClarificationResponse>(response))

export const apiListHistory = (page = 1, pageSize = 20, patient = ''): Promise<WorkflowHistoryResponse> => {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize), patient })
  return fetch(`${BASE}/api/workflow/list/history?${params}`, { headers: authHeaders() }).then((response) => handle<WorkflowHistoryResponse>(response))
}

// ---- 患者端聊天（免登录，不带 token；接口不会返回 401，不会触发 handle 的自动刷新）----
export const apiPatientChat = (sessionId: string, message: string): Promise<PatientChatResponse> =>
  fetch(`${BASE}/api/patient/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId || '', message }),
  }).then((response) => handle<PatientChatResponse>(response))

export const apiPatientChatHistory = (sessionId: string, limit = 50): Promise<PatientChatHistoryResponse> =>
  fetch(`${BASE}/api/patient/chat/history?session_id=${encodeURIComponent(sessionId)}&limit=${limit}`)
    .then((response) => handle<PatientChatHistoryResponse>(response))

export const apiPatientSessions = (sessionIds: string[]): Promise<PatientChatSessionsResponse> =>
  fetch(`${BASE}/api/patient/chat/sessions?ids=${encodeURIComponent(sessionIds.join(','))}`)
    .then((response) => handle<PatientChatSessionsResponse>(response))
