# Independent base R checks of the fractional basis, bias and variance identity.
set.seed(2026)
check <- function(label, value, target, tol) {
  gap <- max(abs(value - target))
  ok <- is.finite(gap) && gap <= tol
  cat(sprintf("[%s] %s: max error %.5g (tolerance %.5g)\n",
              if (ok) "PASS" else "FAIL", label, gap, tol))
  if (!ok) quit(status = 1)
}
grid <- (0:8)[-5]/8
powers <- function(a) c(1,1/2+a/2+a^2,1/3+8*a^2/3)
check("anchors", c(powers(0), powers(1)), c(1,1/2,1/3,1,2,3), 1e-14)
check("grid separation", min(abs(grid-.5)), .125, 1e-14)
integral <- function(fun, ends) {
  ends <- sort(unique(ends))
  sum(vapply(seq_len(length(ends)-1), function(j)
    integrate(fun, ends[j], ends[j+1], rel.tol=1e-11,abs.tol=1e-13,subdivisions=500L)$value, 0.))
}
B <- 4.685
phi <- function(x,p) sign(x)*(abs(x)*pmax(1-(x/B)^2,0)^2)^p
risk <- function(a,shape,n) {
  p <- powers(a)
  k <- 1.4826*qgamma(.5,1/shape)^(1/shape)
  s <- k/sqrt(gamma(3/shape)/gamma(1/shape))
  dens <- function(x) shape*k/gamma(1/shape)*exp(-abs(k*x)^shape)
  F <- outer(p,p,Vectorize(function(r,q) integral(function(x)
      phi(x,r)*phi(x,q)*dens(x), c(0,B))))
  b <- vapply(p,function(q) integral(function(x)
    phi(x,q)*shape*k^shape*x^(shape-1)*dens(x), c(0,B)),0.)
  slope <- function(d) vapply(p,function(q) integral(function(x)
    (phi(x+d,q)-phi(x-d,q))*dens(x)/(2*d),c(0,d,B-d,B,B+d)),0.)
  bd <- slope(n^(-1/5))
  ref <- slope(.15*n^(-1/4))
  h <- solve(F,bd)
  J <- sum(h*bd)
  w <- h/J
  criterion <- function(v) {
    g <- w
    g[1] <- g[1]+(1-sum(w*v))/v[1]
    sum(g*(F%*%g))
  }
  s^2*c(1/sum(b*solve(F,b)),1/J,criterion(b),criterion(ref))
}
for (shape in c(2,1,.7)) {
  pop <- vapply(grid,risk,numeric(4),shape=shape,n=32000)
  opt <- grid[apply(pop,1,which.min)]
  truth <- if (shape==2) c(1,1,1,1) else if (shape==1) c(0,.625,.25,.375) else c(0,.625,.25,.25)
  check(paste("population optima shape",shape),opt,truth,1e-12)
  if (shape==.7) check("uncorrected selection loss at fixed width",pop[3,grid==opt[2]]/min(pop[3,]),1.111,5e-4)
}
p <- 1/3
bias <- function(d) integral(function(x) {
  # Unit rate Laplace, using the positive half and integration by parts.
  phi(x,p)*((exp(-abs(x-d))-exp(-x-d))/(2*d)-exp(-x))
}, c(0,d,2*d,.2,B))
d <- .0001
check("Laplace leading coefficient", bias(d)/d^(1+p),-1/((p+1)*(p+2)),.001)
err <- 0
for (j in 1:300) {
  A <- matrix(rnorm(16),4,4)
  F <- crossprod(A)+diag(4)*.15
  b <- c(runif(1,.2,3), rnorm(3))
  bd <- b+rnorm(4,0,.5)
  h <- solve(F,bd)
  Jd <- sum(h*bd)
  w <- h/Jd
  pi0 <- c(1/b[1],0,0,0)
  h0 <- solve(F,b)
  J <- sum(h0*b)
  w0 <- h0/J
  rho <- 1-sum(w*b)
  g <- w+pi0*rho
  loss <- sum(g*(F%*%g))
  u <- (diag(4)-tcrossprod(pi0,b))%*%(w-w0)
  err <- max(err, abs(loss-1/J-sum(u*(F%*%u))),
             abs(loss-1/Jd-2*rho*bd[1]/(b[1]*Jd)-rho^2*F[1,1]/b[1]^2))
}
check("projection and pilot covariance, 300 full asymmetric systems",err,0,1e-10)
