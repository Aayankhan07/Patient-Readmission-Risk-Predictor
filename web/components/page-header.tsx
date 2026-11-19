import type { ReactNode } from "react";

export function PageHeader({
  eyebrow,
  title,
  children,
}: {
  eyebrow: string;
  title: string;
  children?: ReactNode;
}) {
  return (
    <header className="mb-6">
      <p className="eyebrow">{eyebrow}</p>
      <h1 className="mt-1 text-3xl font-semibold md:text-4xl">{title}</h1>
      {children ? (
        <div className="mt-3 max-w-2xl text-sm leading-relaxed text-ink-soft">
          {children}
        </div>
      ) : null}
    </header>
  );
}

export function Panel({
  title,
  tag,
  children,
  className = "",
}: {
  title?: string;
  tag?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel p-5 ${className}`}>
      {tag ? <p className="eyebrow mb-1">{tag}</p> : null}
      {title ? <h2 className="text-lg font-semibold">{title}</h2> : null}
      <div className={title || tag ? "mt-3" : ""}>{children}</div>
    </section>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <p className="mt-4 border-l-2 border-rule pl-3 text-xs leading-relaxed text-ink-soft">
      {children}
    </p>
  );
}
