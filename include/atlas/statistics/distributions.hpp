#pragma once

namespace atlas::statistics {

double normal_pdf(double x, double mean = 0.0, double standard_deviation = 1.0);
double normal_cdf(double x, double mean = 0.0, double standard_deviation = 1.0);
double normal_quantile(double probability, double mean = 0.0, double standard_deviation = 1.0);

double uniform_pdf(double x, double a, double b);
double uniform_cdf(double x, double a, double b);
double uniform_quantile(double probability, double a, double b);

double exponential_pdf(double x, double rate);
double exponential_cdf(double x, double rate);
double exponential_quantile(double probability, double rate);

double binomial_pmf(int k, int n, double probability);
double binomial_cdf(int k, int n, double probability);
double poisson_pmf(int k, double lambda);
double poisson_cdf(int k, double lambda);

double beta_pdf(double x, double alpha, double beta);
double beta_cdf(double x, double alpha, double beta);
double gamma_pdf(double x, double shape, double rate);
double gamma_cdf(double x, double shape, double rate);

}  // namespace atlas::statistics
