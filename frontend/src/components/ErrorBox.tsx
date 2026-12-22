import { ApiError, NetworkError } from "../api";

function bodyText(error: ApiError): string {
  if (error.bodyJson !== undefined) {
    return JSON.stringify(error.bodyJson, null, 2);
  }
  return error.bodyText === "" ? "(réponse vide)" : error.bodyText;
}

interface ErrorBoxProps {
  error: unknown;
  title?: string;
}

/** Renders API failures verbatim: status line plus the untouched response body. */
export function ErrorBox({ error, title }: ErrorBoxProps) {
  if (error === null || error === undefined) return null;
  const prefix = title === undefined ? "" : `${title} — `;

  if (error instanceof ApiError) {
    return (
      <div className="my-2 rounded border border-fail bg-fail-wash p-2 text-sm">
        <div className="font-semibold text-fail">
          {prefix}l'API a refusé la requête (HTTP {error.status})
        </div>
        <div className="mono mt-1 break-all text-muted">
          {error.method} {error.url}
        </div>
        <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-all text-xs text-ink">
          {bodyText(error)}
        </pre>
      </div>
    );
  }

  if (error instanceof NetworkError) {
    return (
      <div className="my-2 rounded border border-fail bg-fail-wash p-2 text-sm">
        <div className="font-semibold text-fail">
          {prefix}l'API est injoignable
        </div>
        <div className="mono mt-1 break-all text-muted">
          {error.method} {error.url}
        </div>
        <div className="mt-1 text-xs">{error.message}</div>
        <div className="mt-1 text-xs text-muted">
          Vérifiez que le backend écoute sur cette adresse et qu'il autorise
          l'origine du navigateur (CORS). Si le navigateur signale une erreur
          CORS, c'est le backend qui doit ajouter le middleware.
        </div>
      </div>
    );
  }

  return (
    <div className="my-2 rounded border border-fail bg-fail-wash p-2 text-sm">
      <div className="font-semibold text-fail">{prefix}erreur inattendue</div>
      <pre className="mt-1 whitespace-pre-wrap break-all text-xs">
        {error instanceof Error ? `${error.name}: ${error.message}` : String(error)}
      </pre>
    </div>
  );
}
