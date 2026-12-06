import { Component, ErrorInfo, ReactNode } from 'react';

interface Props {
  children: ReactNode;
  fallback?: ReactNode;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('Uncaught error caught by ErrorBoundary:', error, errorInfo);
  }

  public render() {
    if (this.state.hasError) {
      if (this.fallbackComponent()) {
        return this.fallbackComponent();
      }

      return (
        <div className="m-4 flex min-h-[400px] flex-col items-center justify-center rounded-lg border border-crimson-light/25 bg-obsidian-light p-8 text-marble">
          <div className="mb-4 rounded-lg bg-crimson/15 p-3 text-crimson-light">
            <svg
              className="h-8 w-8"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
              />
            </svg>
          </div>
          <h2 className="mb-2 text-base font-semibold text-marble">
            Something went wrong
          </h2>
          <p className="mb-6 max-w-md text-center font-mono text-xs text-marble-dim">
            {this.state.error?.message || 'An unexpected rendering error occurred.'}
          </p>
          <button
            type="button"
            onClick={() => {
              this.setState({ hasError: false, error: null });
              window.location.reload();
            }}
            className="rounded-md bg-gold px-4 py-2 text-sm font-medium text-obsidian transition-colors hover:bg-gold-light"
          >
            Reload Studio
          </button>
        </div>
      );
    }

    return this.props.children;
  }

  private fallbackComponent(): ReactNode {
    return this.props.fallback || null;
  }
}
