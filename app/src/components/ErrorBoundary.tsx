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
        <div className="flex flex-col items-center justify-center min-h-[400px] p-8 bg-obsidian text-marble rounded-xl border border-crimson/30 m-4">
          <div className="p-4 rounded-full bg-crimson/20 text-crimson mb-4">
            <svg
              className="w-10 h-10"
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
          <h2 className="text-xl font-display font-bold text-gold mb-2">
            Something went wrong
          </h2>
          <p className="text-sm text-marble-dim max-w-md text-center mb-6 font-mono text-xs">
            {this.state.error?.message || 'An unexpected rendering error occurred.'}
          </p>
          <button
            onClick={() => {
              this.setState({ hasError: false, error: null });
              window.location.reload();
            }}
            className="px-4 py-2 bg-gold text-obsidian rounded font-semibold text-sm hover:bg-gold-light transition-colors"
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
