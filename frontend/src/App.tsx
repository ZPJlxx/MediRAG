import { useEffect, useState } from 'react'
import Login from './views/Login'
import Workspace from './views/Workspace'
import KnowledgePanel from './views/KnowledgePanel'
import UsersPanel from './views/UsersPanel'
import PatientChat from './views/PatientChat'
import { currentUser, apiLogout } from './api'
import type { UserInfo } from './types'

type TabKey = 'workspace' | 'knowledge' | 'users'

interface TabItem {
  key: TabKey
  label: string
}

export default function App() {
  const [user, setUser] = useState<UserInfo | null>(currentUser())
  const [tab, setTab] = useState<TabKey>('workspace')
  // 患者端免登录入口：#/chat 直接进入聊天界面（不经过医生登录）。
  // hash 是响应式的：登录页点「患者快速咨询」改 hash 也要切页面，故监听 hashchange。
  const [patientMode, setPatientMode] = useState(
    typeof window !== 'undefined' && window.location.hash === '#/chat'
  )
  useEffect(() => {
    const onHashChange = () => setPatientMode(window.location.hash === '#/chat')
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  if (patientMode) {
    return <PatientChat />
  }

  if (!user) {
    return <Login onLogin={setUser} />
  }

  const tabs: TabItem[] = [
    { key: 'workspace', label: '🩺 诊疗工作台' },
    { key: 'knowledge', label: '📚 医学知识库' },
    ...(user.role === 'admin' ? [{ key: 'users' as const, label: '👤 用户管理' }] : []),
  ]

  return (
    <div className="app">
      <div className="topbar">
        <div className="brand">
          MediRAG<small>智慧医疗辅助诊疗平台 · 证据可溯源</small>
        </div>
        <div className="session">
          <span>{user.nickname || user.username}</span>
          <span className="role-tag">{user.role === 'admin' ? '管理员' : '医生'}</span>
          <button type="button" className="logout-btn" onClick={apiLogout}>退出登录</button>
        </div>
      </div>

      <div className="tabs">
        {tabs.map((t) => (
          <button key={t.key} className={`tab ${tab === t.key ? 'active' : ''}`} onClick={() => setTab(t.key)}>
            {t.label}
          </button>
        ))}
      </div>

      <div className="main">
        {tab === 'workspace' && <Workspace />}
        {tab === 'knowledge' && <KnowledgePanel />}
        {tab === 'users' && <UsersPanel />}
      </div>

      <div className="disclaimer">
        ⚠️ 本系统仅供演示与辅助参考，不能替代执业医师的诊断与治疗决策；医疗决策请以临床规范和医师判断为准。
      </div>
    </div>
  )
}
