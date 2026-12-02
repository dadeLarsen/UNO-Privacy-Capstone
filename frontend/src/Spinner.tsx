// A turning arc that says the model is working right now. It takes the colour of the text beside it.
function Spinner() {
  return (
    <svg aria-hidden="true" className="spinner" fill="none" height="16" stroke="currentColor" strokeLinecap="round" strokeWidth="2.2" viewBox="0 0 24 24" width="16">
      <path d="M12 3a9 9 0 1 0 9 9" />
    </svg>
  )
}

export default Spinner
