export type UserRole = 'admin' | 'doctor'

export interface UserInfo {
  id: number
  username: string
  nickname: string
  role: UserRole
}

export interface UserListItem extends UserInfo {
  is_active: boolean
}

export interface LoginResponse {
  token: string
  user: UserInfo
}

export interface UserCreateRequest {
  username: string
  password: string
  nickname?: string
  role?: UserRole
}

export interface UserUpdateRequest {
  nickname?: string
  role?: UserRole
  is_active?: boolean
  password?: string
}

export interface SuccessResponse {
  success: true
}

export interface ApiErrorBody {
  code?: string
  message?: string
  request_id?: string | null
  detail?: unknown
}

export interface Citation {
  source: string
  location: string
  snippet: string
}

export interface KnowledgeFile {
  filename: string
  size_bytes: number
  created_at: string
}

export interface RetrievalRuntimeStatus {
  embedding?: {
    provider?: string
    model?: string | null
    available?: boolean
    status_message?: string
    fingerprint?: string
  }
  rerank?: {
    provider?: string
    model?: string | null
    enabled?: boolean
    available?: boolean
    status_message?: string
  }
  knowledge_ready?: boolean
}

export interface KnowledgeListResponse {
  files: KnowledgeFile[]
  rag_enabled: boolean
  runtime: RetrievalRuntimeStatus
}

export interface UploadKnowledgeResponse {
  success: true
  filename: string
  size_bytes: number
}

export interface KnowledgeSearchResponse {
  success: true
  query: string
  results: Citation[]
}

export type InquiryStatusCode = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 99

export interface StartWorkflowRequest {
  patient_name: string
  patient_age?: number | null
  patient_gender?: string
  allergy_history?: string[]
  symptom_description: string
  use_rag?: boolean
}

export interface StartWorkflowResponse {
  success: true
  inquiry_record_id: number
  waiting_lab: boolean
  lab_tests_needed: string[]
  status_label?: string | null
}

export interface WorkflowPatient {
  name: string
  age: number | null
  gender: string
  allergy_history: string[]
  symptom_description: string
}

export interface ClarifyQuestion {
  dimension?: string
  question: string
}

export interface WorkflowEvent {
  stage: string
  status: string
  detail?: string
  time: string
}

export interface PossibleDisease {
  disease: string
  probability: number
  [key: string]: unknown
}

export interface SymptomAnalysisResult {
  key_symptoms?: string[]
  possible_causes?: string[]
  possible_diseases?: PossibleDisease[]
  further_information_needed?: string[]
  lab_tests_needed?: string[]
  citations?: Citation[]
}

export interface HypothesisVerificationResult {
  disease: string
  support_score: number
  matched_criteria?: string[]
  missing_information?: string[]
  rationale?: string
  citations?: Citation[]
}

export interface DiagnosisAnalysisResult {
  main_diagnosis?: string
  differential_diagnoses?: string[]
  diagnosis_basis?: string[]
  certainty?: number | null
  citations?: Citation[]
}

export interface MedicationAdvice {
  drug_name?: string
  dosage?: string
  duration?: string
  precautions?: string
  [key: string]: unknown
}

export interface TreatmentAdviceResult {
  treatment_plan?: Record<string, unknown>
  medication_advice?: MedicationAdvice[]
  lifestyle_advice?: string[]
  follow_up_advice?: string[]
  warning_signals?: string[]
  citations?: Citation[]
}

export interface WorkflowStatusResponse {
  success: true
  inquiry_record_id: number
  main_status: InquiryStatusCode
  status_label: string
  waiting_lab: boolean
  waiting_clarification: boolean
  clarify_questions: ClarifyQuestion[]
  lab_tests_needed: string[]
  patient: WorkflowPatient
  use_rag: boolean
  symptom_analysis: SymptomAnalysisResult | null
  symptom_citations: Citation[]
  hypothesis_verifications: HypothesisVerificationResult[]
  diagnosis: DiagnosisAnalysisResult | null
  diagnosis_citations: Citation[]
  treatment: TreatmentAdviceResult | null
  treatment_citations: Citation[]
  events: WorkflowEvent[]
}

export interface WorkflowHistoryItem {
  id: number
  patient_name: string
  main_status: InquiryStatusCode
  status_label: string
  use_rag: boolean
  created_at: string
  symptom_brief: string
}

export interface WorkflowHistoryResponse {
  items: WorkflowHistoryItem[]
  total: number
  page: number
  page_size: number
}

export interface LabResultItem {
  test_name: string
  result_value: string
  unit?: string
  reference_range?: string
  is_abnormal?: boolean
}

export interface ClarifyAnswerItem {
  question: string
  answer: string
}

export interface SubmitLabResultsResponse {
  success: true
  message: string
  status: WorkflowStatusResponse
}

export interface SubmitClarificationResponse {
  success: true
  message: string
  status: WorkflowStatusResponse
}

export type KnownPatientIntent = 'chitchat' | 'consult' | 'inquiry' | 'emergency'
export type PatientIntent = KnownPatientIntent | (string & {})

export interface PatientChatResponse {
  success: true
  session_id: string
  intent: PatientIntent
  intent_label: string
  confidence: number
  by_rule: boolean
  reply: string
  citations: Citation[]
  disclaimer: string
}

export interface PatientChatMessage {
  role: 'user' | 'assistant' | string
  content: string
  intent?: PatientIntent | ''
  citations?: Citation[]
}

export interface PatientChatHistoryResponse {
  success: true
  session_id: string
  messages: PatientChatMessage[]
}

export interface PatientChatSessionSummary {
  session_id: string
  message_count: number
  first_message: string
  last_time: string
}

export interface PatientChatSessionsResponse {
  success: true
  sessions: PatientChatSessionSummary[]
}
