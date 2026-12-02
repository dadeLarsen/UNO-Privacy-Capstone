import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
// The two typefaces ship with the app, so it looks the same offline as on any machine.
import '@fontsource-variable/public-sans'
import '@fontsource-variable/source-serif-4/opsz.css'
import './index.css'
import App from './App.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
