import { Link } from "react-router-dom";

export function NotFoundPage() {
  return (
    <div className="page">
      <section className="card empty-preview">
        <h1>Page not found</h1>
        <p>The requested page does not exist in this application.</p>
        <Link className="button button-primary" to="/">
          Go to dashboard
        </Link>
      </section>
    </div>
  );
}
