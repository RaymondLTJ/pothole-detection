import { NavLink, Outlet } from "react-router-dom";

export function Layout() {
  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="header-inner">
          <NavLink to="/" className="brand">
            <span className="brand-mark" aria-hidden="true" />
            <span>
              <span className="brand-title">Pothole Detection</span>
              <span className="brand-subtitle">Local YOLOv8 workspace</span>
            </span>
          </NavLink>
          <nav className="main-nav" aria-label="Main navigation">
            <NavLink
              to="/"
              end
              className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
            >
              Dashboard
            </NavLink>
            <NavLink
              to="/image"
              className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
            >
              Image detection
            </NavLink>
            <NavLink
              to="/video"
              className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
            >
              Video detection
            </NavLink>
          </nav>
        </div>
      </header>

      <main className="app-main">
        <Outlet />
      </main>

      <footer className="app-footer">
        <span>All processing runs on this machine. No cloud inference.</span>
        <span>Single class: pothole (class 0).</span>
      </footer>
    </div>
  );
}
