import React, { Suspense, lazy } from 'react';
import { createBrowserRouter } from 'react-router-dom';
import App from './App';
import { ErrorBoundary } from './components/ErrorBoundary';

const Home = lazy(() => import('./pages/home').then((m) => ({ default: m.Home })));
const AIAssistant = lazy(() => import('./pages/ai-assistant').then((m) => ({ default: m.AIAssistant })));
const Assets = lazy(() => import('./pages/assets').then((m) => ({ default: m.Assets })));
const GameDesign = lazy(() => import('./pages/game-design'));
const ArtDirection = lazy(() => import('./pages/art-direction'));
const Generations = lazy(() => import('./pages/generations'));
const Settings = lazy(() => import('./pages/settings'));

const PageLoader = () => (
  <div className="flex-1 flex items-center justify-center p-12 text-gold">
    <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-gold" />
  </div>
);

const withSuspense = (Component: React.ComponentType) => (
  <ErrorBoundary>
    <Suspense fallback={<PageLoader />}>
      <Component />
    </Suspense>
  </ErrorBoundary>
);

export const router = createBrowserRouter([
  {
    path: '/',
    element: (
      <ErrorBoundary>
        <App />
      </ErrorBoundary>
    ),
    children: [
      {
        index: true,
        element: withSuspense(Home),
      },
      {
        path: 'ai-assistant',
        element: withSuspense(AIAssistant),
      },
      {
        path: 'assets',
        element: withSuspense(Assets),
      },
      {
        path: 'game-design',
        element: withSuspense(GameDesign),
      },
      {
        path: 'art-direction',
        element: withSuspense(ArtDirection),
      },
      {
        path: 'generations',
        element: withSuspense(Generations),
      },
      {
        path: 'settings',
        element: withSuspense(Settings),
      },
    ],
  },
]);
