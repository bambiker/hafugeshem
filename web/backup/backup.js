// Our own background map and place names, loaded only when OpenStreetMap's servers do not serve this site.
// Data © OpenStreetMap contributors (ODbL), map file cut from the Protomaps build.
const MAP_FILE = "https://bambiker.github.io/hafugeshem-map/israel.pmtiles";
const FLAVOR = {"background":"#c9d2db","earth":"#efece6","park_a":"#e6efe0","park_b":"#dcead4","hospital":"#f3ecea","industrial":"#e6e3de","school":"#f3f0ea","wood_a":"#e6efe0","wood_b":"#dfebd8","pedestrian":"#e3e0d4","scrub_a":"#edf1e7","scrub_b":"#e8eee2","glacier":"#e7e7e7","sand":"#e2e0d7","beach":"#e8e4d0","aerodrome":"#dadbdf","runway":"#e9e9ed","water":"#c9d2db","zoo":"#c6dcdc","military":"#e8e4de","tunnel_other_casing":"#e0e0e0","tunnel_minor_casing":"#e0e0e0","tunnel_link_casing":"#e0e0e0","tunnel_major_casing":"#e0e0e0","tunnel_highway_casing":"#e0e0e0","tunnel_other":"#d5d5d5","tunnel_minor":"#d5d5d5","tunnel_link":"#d5d5d5","tunnel_major":"#d5d5d5","tunnel_highway":"#d5d5d5","pier":"#e0e0e0","buildings":"#d9d2c8","minor_service_casing":"#c9c2b6","minor_casing":"#b9b1a4","link_casing":"#e0e0e0","major_casing_late":"#cfc7b8","highway_casing_late":"#dcb878","other":"#fff","minor_service":"#fff","minor_a":"#fff","minor_b":"#fff","link":"#fbe9c9","major_casing_early":"#cfc7b8","major":"#fdf6e3","highway_casing_early":"#dcb878","highway":"#f6d9a8","railway":"#a7b1b3","boundaries":"#8d7f9c","bridges_other_casing":"#e0e0e0","bridges_minor_casing":"#e0e0e0","bridges_link_casing":"#e0e0e0","bridges_major_casing":"#e0e0e0","bridges_highway_casing":"#e0e0e0","bridges_other":"#ebebeb","bridges_minor":"#ffffff","bridges_link":"#ffffff","bridges_major":"#f5f5f5","bridges_highway":"#f6d9a8","roads_label_minor":"#91888b","roads_label_minor_halo":"#ffffff","roads_label_major":"#938a8d","roads_label_major_halo":"#ffffff","ocean_label":"#728dd4","subplace_label":"#8f8f8f","subplace_label_halo":"#e0e0e0","city_label":"#5c5c5c","city_label_halo":"#e0e0e0","state_label":"#b3b3b3","state_label_halo":"#e0e0e0","country_label":"#a3a3a3","address_label":"#91888b","address_label_halo":"#ffffff"};

async function backupLayers(m) {
const P=protomapsL,src=new P.PmtilesSource(window.MAP_FILE_TEST||MAP_FILE,true),raw=src.p;
await raw.getHeader();                                   // throws when our file cannot be reached either
const mem=new Map(),get=raw.getZxy.bind(raw);
raw.getZxy=(z,x,y)=>{const k=z+'/'+x+'/'+y;if(!mem.has(k)){const t=get(z,x,y);mem.set(k,t);t.catch(()=>mem.delete(k))}return mem.get(k)};   // both layers share one download
const names=['name:he','name'],halo={stroke:'rgba(255,255,255,.85)',width:2},kind=(...k)=>(z,f)=>k.includes(f.props.kind),num=(o,k)=>typeof o[k]==='number'?o[k]:99;
const W=(...st)=>P.exp(1.5,st),road=(test,color,w,minz)=>({dataLayer:'roads',minzoom:minz,symbolizer:new P.LineSymbolizer({color,width:w}),filter:(z,f)=>test(f.props)});
const big=p=>p.kind==='major_road'&&['primary','trunk'].includes(p.kind_detail),mid=p=>p.kind==='major_road'&&p.kind_detail==='secondary',
 low=p=>p.kind==='major_road'&&!big(p)&&!mid(p),small=p=>p.kind==='minor_road'&&p.kind_detail!=='service',fast=p=>p.kind==='highway';
const roads=[
 road(small,'#aaa194',W([12,.5],[13,2],[14,3.6],[16,9]),12),road(small,'#ffffff',W([12,.2],[13,1],[14,2.4],[16,7.4]),13),
 road(low,'#a39a8c',W([10,.4],[11,1.5],[13,3.6],[14,5.4],[16,12]),10),road(low,'#ffffff',W([10,.2],[11,.8],[13,2.4],[14,4],[16,10.4]),11),
 road(mid,'#a68a4c',W([9,.5],[11,2],[13,4.2],[14,6],[16,13]),9),road(big,'#a6762f',W([7,.6],[8,1],[11,2.6],[13,5],[14,7],[16,14]),7),road(fast,'#9c3a44',W([6,.8],[8,2],[11,3.6],[13,5.6],[14,7.4],[16,14]),6),
 road(mid,'#fbe9ae',W([9,.3],[11,1.2],[13,3],[14,4.6],[16,11.4]),9),road(big,'#f9c983',W([7,.4],[8,.7],[11,1.7],[13,3.8],[14,5.6],[16,12.4]),7),road(fast,'#e77784',W([6,.6],[8,1.3],[11,2.4],[13,4.2],[14,5.8],[16,12.2]),6)];
const labels=[
 {dataLayer:'places',minzoom:9,symbolizer:new P.CenteredTextSymbolizer({labelProps:names,fill:'#2b3444',...halo,font:(z,f)=>f&&f.props.population_rank>9?'700 15px sans-serif':'500 12.5px sans-serif'}),sort:(a,b)=>num(a,'min_zoom')-num(b,'min_zoom'),filter:kind('locality')},
 {dataLayer:'places',maxzoom:8,symbolizer:new P.CenteredTextSymbolizer({labelProps:names,fill:'#2b3444',...halo,font:'600 13px sans-serif'}),sort:(a,b)=>num(a,'min_zoom')-num(b,'min_zoom')||num(b,'population_rank')-num(a,'population_rank'),filter:kind('locality')},
 {dataLayer:'places',minzoom:12,symbolizer:new P.CenteredTextSymbolizer({labelProps:names,fill:'#5b6b84',...halo,font:'600 12px sans-serif'}),filter:kind('neighbourhood','macrohood')},
 {dataLayer:'roads',minzoom:13,symbolizer:new P.LineLabelSymbolizer({labelProps:names,fill:'#3f3a33',stroke:'#fff',width:2,font:'500 11.5px sans-serif'}),filter:kind('highway','major_road')}];
// canvas text is placed by its left edge, while the words themselves run right to left
const ltr=l=>{const c=l.createTile.bind(l);l.createTile=(...a)=>{const t=c(...a);t.dir='ltr';const g=t.getContext('2d');for(const k of ['fillText','strokeText']){const o=g[k].bind(g);g[k]=(x,...r)=>o('\u202B'+x+'\u202C',...r)}return t};return l};
m.createPane('labels').style.zIndex=450;m.getPane('labels').style.pointerEvents='none';      // names stay above the rain
const o={url:raw,maxDataZoom:13,maxZoom:13,attribution:'© OpenStreetMap, Protomaps'};
return [ltr(P.leafletLayer({...o,paintRules:[...P.paintRules(FLAVOR),...roads],labelRules:[],backgroundColor:FLAVOR.background})),
        ltr(P.leafletLayer({...o,paintRules:[],labelRules:labels,pane:'labels'}))];
}

// places.json: a 250 m grid that says which town each square belongs to (run lengths, base 36), and neighbourhoods as points
function backupPlaces(d) {
  const grid = new Uint16Array(d.w * d.h);
  let at = 0;
  for (const r of d.runs.split(" ")) {
    const [v, n] = r.split(",").map(x => parseInt(x, 36));
    grid.fill(v, at, at += n || 1);
  }
  return (lat, lon) => {
    const i = Math.floor((lat - d.S) / d.dy), j = Math.floor((lon - d.W) / d.dx);
    const v = i >= 0 && j >= 0 && i < d.h && j < d.w ? grid[i * d.w + j] : 0;
    if (!v) return null;
    const t = (v - 1) >> 1, town = d.towns[t];
    if ((v - 1) & 1) return `ליד ${town}`;
    let part = null, best = Infinity;
    for (const [name, la, lo, r, of] of d.parts) {
      if (of !== t) continue;
      const km = Math.hypot((la - lat) * 111.2, (lo - lon) * 94.5);
      if (km < r + 0.3 && km - r < best) { best = km - r; part = name; }
    }
    return part ? `${part}, ${town}` : town;
  };
}
