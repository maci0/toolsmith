import React, { useState } from "react";

export function Weather({ city }) {
  const [data, setData] = useState(null);
  React.useEffect(() => {
    fetch(`/weather/${city}`).then(r => r.json()).then(setData);
  }, [city]);
  return <div className="weather">{data ? data.temp : "loading"}</div>;
}
